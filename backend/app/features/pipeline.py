"""Feature pipeline: OHLCV -> multi-angle, strictly causal feature matrix.

Feature store layout: ``data/features/symbol=<S>/timeframe=<TF>/data.parquet`` plus a
``manifest.json`` (feature-set version, parameters, columns, row count, time span).
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import TIMEFRAME_MINUTES, SessionCalendar
from backend.app.features.auction import prev_day_profile_features, vwap_features
from backend.app.features.common import data_ok_flag, join_higher_timeframe
from backend.app.features.cross_asset import cross_asset_features
from backend.app.features.fvg import fvg_features
from backend.app.features.liquidity import liquidity_features
from backend.app.features.regime import regime_features
from backend.app.features.structure import structure_features
from backend.app.storage.parquet_store import ParquetMarketStore

FEATURE_SET_VERSION = "fs1.0"

# Reference instrument for cross-asset features: symbol -> (reference, positively correlated)
CROSS_ASSET_REFS: dict[str, tuple[str, bool]] = {
    "XAUUSD": ("EURUSD", True),  # both anti-USD; EURUSD is the long-history DXY proxy
    "EURUSD": ("GBPUSD", True),
    "GBPUSD": ("EURUSD", True),
}

HTF_CONTEXT: dict[Timeframe, list[Timeframe]] = {
    Timeframe.M5: [Timeframe.H1, Timeframe.H4],
    Timeframe.M15: [Timeframe.H1, Timeframe.H4],
    Timeframe.H1: [Timeframe.H4],
}


def compute_bar_features(
    bars: pl.DataFrame, timeframe: Timeframe, calendar: SessionCalendar
) -> pl.DataFrame:
    """Single-timeframe features. Pure function of the bars (used by the lookahead tests)."""
    df = bars.sort("timestamp_utc")
    df = regime_features(df)
    df = structure_features(df)
    df = fvg_features(df)
    if timeframe != Timeframe.D1:
        df = liquidity_features(df, calendar, TIMEFRAME_MINUTES[timeframe])
        df = vwap_features(df, calendar)
        df = prev_day_profile_features(df, calendar)
    return df


def build_features(symbol: str, timeframe: Timeframe, store: ParquetMarketStore) -> pl.DataFrame:
    spec = get_instrument(symbol)
    if spec is None:
        raise ValueError(f"Unknown instrument {symbol}")
    bars = store.read_partition(spec.symbol, timeframe.value)
    if bars is None:
        raise ValueError(f"No {spec.symbol}/{timeframe.value} data; ingest it first")
    cal = spec.calendar
    df = compute_bar_features(bars, timeframe, cal)

    for htf in HTF_CONTEXT.get(timeframe, []):
        htf_bars = store.read_partition(spec.symbol, htf.value)
        if htf_bars is None:
            continue
        htf_feats = structure_features(regime_features(htf_bars.sort("timestamp_utc")))
        df = join_higher_timeframe(
            df,
            timeframe,
            htf_feats,
            htf,
            ["trend", "premium_discount", "hurst", "efficiency_ratio"],
            cal,
            f"{htf.value}_",
        )
    d1 = store.read_partition(spec.symbol, Timeframe.D1.value)
    if d1 is not None and timeframe != Timeframe.D1:
        d1_feats = regime_features(d1.sort("timestamp_utc"))
        df = join_higher_timeframe(
            df, timeframe, d1_feats, Timeframe.D1, ["atr", "atr_z", "hurst"], cal, "d1_"
        )

    ref = CROSS_ASSET_REFS.get(spec.symbol)
    if ref:
        ref_bars = store.read_partition(ref[0], timeframe.value)
        if ref_bars is not None:
            df = cross_asset_features(df, ref_bars, ref[0].lower(), positively_correlated=ref[1])

    return df.with_columns(data_ok_flag(df, timeframe, cal, lookback=48))


class FeatureStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def dataset_dir(self, symbol: str, timeframe: str) -> Path:
        return self.root / f"symbol={symbol.upper()}" / f"timeframe={timeframe}"

    def write(self, df: pl.DataFrame, symbol: str, timeframe: str) -> dict:
        target = self.dataset_dir(symbol, timeframe)
        staging = self.root / f".staging_{symbol}_{timeframe}_{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True)
        df.write_parquet(staging / "data.parquet", compression="zstd")
        manifest = {
            "feature_set": FEATURE_SET_VERSION,
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "rows": df.height,
            "start_utc": df["timestamp_utc"].min().isoformat(),
            "end_utc": df["timestamp_utc"].max().isoformat(),
            "data_ok_share": round(float(df["data_ok"].mean()), 4),
            "columns": {c: str(t) for c, t in df.schema.items()},
            "built_at_utc": datetime.now(UTC).isoformat(),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        return manifest

    def read(self, symbol: str, timeframe: str) -> pl.DataFrame | None:
        path = self.dataset_dir(symbol, timeframe) / "data.parquet"
        return pl.read_parquet(path) if path.exists() else None

    def manifest(self, symbol: str, timeframe: str) -> dict | None:
        path = self.dataset_dir(symbol, timeframe) / "manifest.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None
