"""Per-instrument ingestion recipes: the single place that says where each dataset comes from."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.ingestion.materialize import materialize_m1
from backend.app.ingestion.mt5_csv_importer import load_mt5_csv, splice_with_backfill
from backend.app.ingestion.tickstory_importer import load_tickstory_files
from backend.app.ingestion.yfinance_loader import sync_yfinance_symbol
from backend.app.storage.parquet_store import ParquetMarketStore

logger = logging.getLogger(__name__)

YF_TIMEFRAMES = [Timeframe.M15, Timeframe.H1, Timeframe.D1]


@dataclass(frozen=True)
class Recipe:
    symbol: str
    kind: str  # "mt5" | "yfinance"
    tickstory_backfill: bool = False
    supersedes: frozenset[str] = field(default_factory=frozenset)


RECIPES: dict[str, Recipe] = {
    "XAUUSD": Recipe("XAUUSD", "mt5", tickstory_backfill=True),
    "NAS100": Recipe("NAS100", "mt5", supersedes=frozenset({"yfinance:NQ=F"})),
    "EURUSD": Recipe("EURUSD", "mt5"),
    "GBPUSD": Recipe("GBPUSD", "mt5"),
    "BTCUSD": Recipe("BTCUSD", "mt5"),
    "NIFTY": Recipe("NIFTY", "yfinance"),
    "BANKNIFTY": Recipe("BANKNIFTY", "yfinance"),
    "FINNIFTY": Recipe("FINNIFTY", "yfinance"),
    "DXY": Recipe("DXY", "yfinance"),
    "VIX": Recipe("VIX", "yfinance"),
    "US10Y": Recipe("US10Y", "yfinance"),
}


def find_mt5_export(directory: Path, mt5_symbol: str) -> Path:
    candidates = sorted(
        directory.glob(f"{mt5_symbol}_M1_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not candidates:
        raise FileNotFoundError(f"No MT5 export {mt5_symbol}_M1_*.csv in {directory}")
    return candidates[0]


def run_recipe(
    symbol: str, store: ParquetMarketStore, settings: Settings
) -> dict[str, DataQualitySummary]:
    spec = get_instrument(symbol)
    recipe = RECIPES.get(symbol.upper())
    if spec is None or recipe is None:
        raise ValueError(f"No ingestion recipe for {symbol}")

    if recipe.kind == "yfinance":
        return {tf.value: sync_yfinance_symbol(spec.symbol, tf, store) for tf in YF_TIMEFRAMES}

    if not spec.mt5_symbol:
        raise ValueError(f"{symbol} has no mt5_symbol mapping")
    m1 = load_mt5_csv(find_mt5_export(settings.mt5_csv_dir, spec.mt5_symbol), spec.symbol)
    if recipe.tickstory_backfill:
        backfill = load_tickstory_files(settings.tickstory_xauusd_csvs, spec.symbol)
        m1, stats = splice_with_backfill(m1, backfill)
        logger.info("%s Tickstory backfill spliced: %s", spec.symbol, stats)
    return materialize_m1(m1, spec.symbol, store, supersedes=set(recipe.supersedes))
