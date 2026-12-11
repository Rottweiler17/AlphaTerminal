"""MT5 "Export bars" CSV importer (tab-separated ``<DATE> <TIME> <OPEN> ... <SPREAD>``).

Verified on the 2020-present exports: timestamps are UTC (gold closes match Tickstory UTC
99.9% within 3bp at zero offset), early history is padded with H1/D1 bars before true M1
data begins, and ``<SPREAD>`` is in broker points with 0 meaning "not recorded".
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import OHLCV_COLUMNS, ensure_spread_column

M1_DETECT_WINDOW = 500
M1_DETECT_SHARE = 0.8


class SpliceError(ValueError):
    """Raised when a backfill source disagrees with the primary feed on their overlap."""


def detect_m1_start(ts: pl.Series) -> int:
    """Index of the first row from which bars are (mostly) consecutive minutes."""
    diffs = ts.diff().dt.total_minutes().fill_null(0).to_numpy()
    if len(diffs) < M1_DETECT_WINDOW:
        return 0
    ones = (diffs == 1).astype(np.int32)
    window_counts = np.convolve(ones, np.ones(M1_DETECT_WINDOW, dtype=np.int32), "valid")
    hits = np.nonzero(window_counts >= M1_DETECT_SHARE * M1_DETECT_WINDOW)[0]
    if len(hits) == 0:
        raise ValueError("No M1 section found in MT5 export")
    start = int(hits[0])
    # Step past leading coarse bars inside the first window.
    while start < len(diffs) - 1 and diffs[start + 1] != 1:
        start += 1
    return start


def _price_digits(open_strings: pl.Series) -> int:
    sample = open_strings.head(20000).drop_nulls()
    decimals = sample.str.split(".").list.get(1, null_on_oob=True).str.len_chars().fill_null(0)
    return int(decimals.max() or 0)


def load_mt5_csv(path: Path, symbol: str, now: datetime | None = None) -> pl.DataFrame:
    """Load an MT5 M1 export into canonical OHLCV (UTC, M1 section only, closed bars only)."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    raw = pl.read_csv(path, separator="\t", infer_schema=False)
    raw = raw.rename({c: c.strip("<>").lower() for c in raw.columns})
    digits = _price_digits(raw["open"])
    point = 10.0**-digits

    df = raw.select(
        pl.lit(symbol.upper()).alias("symbol"),
        pl.lit(Timeframe.M1.value).alias("timeframe"),
        pl.concat_str(["date", "time"], separator=" ")
        .str.strptime(pl.Datetime("us"), "%Y.%m.%d %H:%M:%S")
        .dt.replace_time_zone("UTC")
        .alias("timestamp_utc"),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("tickvol").cast(pl.Float64).alias("volume"),
        pl.lit(f"mt5_csv:{path.stem.split('_')[0]}").alias("source"),
        pl.when(pl.col("spread").cast(pl.Float64) > 0)
        .then(pl.col("spread").cast(pl.Float64) * point)
        .otherwise(None)
        .alias("spread"),
    ).sort("timestamp_utc")

    df = df.slice(detect_m1_start(df["timestamp_utc"]))
    # The export's final bar may still have been forming when it was written.
    df = df.head(max(df.height - 1, 0))
    df = df.filter(pl.col("timestamp_utc") + timedelta(minutes=1) <= now)
    return df.select(OHLCV_COLUMNS)


def splice_with_backfill(
    primary: pl.DataFrame,
    backfill: pl.DataFrame,
    min_overlap: int = 1000,
    max_median_rel_diff: float = 5e-4,
    min_share_within_3bp: float = 0.95,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Prepend ``backfill`` history before ``primary`` starts, after verifying agreement.

    The primary feed wins everywhere it has data; the backfill only fills earlier time.
    """
    primary = ensure_spread_column(primary)
    backfill = ensure_spread_column(backfill)
    cutover = primary["timestamp_utc"].min()
    overlap = primary.select("timestamp_utc", "close").join(
        backfill.select("timestamp_utc", pl.col("close").alias("close_bf")),
        on="timestamp_utc",
        how="inner",
    )
    if overlap.height < min_overlap:
        raise SpliceError(f"Only {overlap.height} overlapping bars; need {min_overlap}")
    rel = ((overlap["close"] - overlap["close_bf"]).abs() / overlap["close_bf"]).to_numpy()
    stats = {
        "overlap_bars": float(overlap.height),
        "median_rel_diff": float(np.median(rel)),
        "share_within_3bp": float(np.mean(rel < 3e-4)),
    }
    if (
        stats["median_rel_diff"] > max_median_rel_diff
        or stats["share_within_3bp"] < min_share_within_3bp
    ):
        raise SpliceError(f"Backfill disagrees with primary feed on overlap: {stats}")
    spliced = pl.concat(
        [
            backfill.filter(pl.col("timestamp_utc") < cutover).select(OHLCV_COLUMNS),
            primary.select(OHLCV_COLUMNS),
        ],
        how="vertical_relaxed",
    ).sort("timestamp_utc")
    return spliced, stats
