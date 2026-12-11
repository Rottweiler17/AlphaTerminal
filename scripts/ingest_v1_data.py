from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import settings
from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.ingestion.tickstory_importer import ingest_tickstory_xauusd
from backend.app.ingestion.yfinance_loader import sync_yfinance_symbol
from backend.app.storage.parquet_store import ParquetMarketStore


def _fmt(qa: DataQualitySummary) -> str:
    return (
        f"{qa.total_rows:,} rows | passed={qa.passed} | coverage={qa.coverage_pct}% | "
        f"gaps={qa.gap_count} ({qa.missing_bars:,} bars) | spikes={qa.spike_count} | "
        f"dropped={qa.dropped_rows}"
    )


def main() -> None:
    store = ParquetMarketStore(settings.parquet_root)

    print("1) Ingesting XAUUSD Tickstory 2018-2025 CSVs -> Parquet (M1..D1)...")
    reports = ingest_tickstory_xauusd(
        csv_paths=[settings.legacy_xauusd_2018_2020, settings.legacy_xauusd_2021_2025],
        store=store,
        symbol="XAUUSD",
    )
    for tf, rep in reports.items():
        print(f"   XAUUSD {tf}: {_fmt(rep)}")

    print("2) Syncing NAS100, NIFTY, BANKNIFTY, FINNIFTY, DXY, VIX via yfinance (15m, 1h & 1d)...")
    for sym in ["NAS100", "NIFTY", "BANKNIFTY", "FINNIFTY", "DXY", "VIX"]:
        for tf in [Timeframe.M15, Timeframe.H1, Timeframe.D1]:
            try:
                qa = sync_yfinance_symbol(sym, tf, store)
                print(f"   {sym} {tf.value}: {_fmt(qa)}")
            except Exception as exc:
                print(f"   [WARN] {sym} {tf.value}: {exc}")


if __name__ == "__main__":
    main()
