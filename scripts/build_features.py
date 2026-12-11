from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import settings  # noqa: E402
from backend.app.domain.market_data import Timeframe  # noqa: E402
from backend.app.features.pipeline import FeatureStore, build_features  # noqa: E402
from backend.app.storage.parquet_store import ParquetMarketStore  # noqa: E402

DEFAULT_JOBS = [
    ("XAUUSD", "5m"),
    ("XAUUSD", "15m"),
    ("XAUUSD", "1h"),
    ("NAS100", "5m"),
    ("NAS100", "15m"),
    ("EURUSD", "5m"),
    ("GBPUSD", "5m"),
    ("BTCUSD", "15m"),
    ("NIFTY", "15m"),
    ("BANKNIFTY", "15m"),
    ("NIFTY", "1h"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build feature store datasets")
    parser.add_argument("jobs", nargs="*", help="SYMBOL:TF pairs, e.g. XAUUSD:5m")
    args = parser.parse_args()
    jobs = [tuple(j.split(":")) for j in args.jobs] or DEFAULT_JOBS
    store = ParquetMarketStore(settings.parquet_root)
    fstore = FeatureStore(settings.features_root)
    failures = 0
    for symbol, tf in jobs:
        t0 = time.perf_counter()
        try:
            df = build_features(symbol, Timeframe(tf), store)
            m = fstore.write(df, symbol, tf)
            print(
                f"{symbol:>9} {tf:>3}: {m['rows']:>9,} rows x {len(m['columns'])} cols | "
                f"data_ok={m['data_ok_share']:.1%} | {time.perf_counter() - t0:5.1f}s"
            )
        except Exception as exc:
            failures += 1
            print(f"{symbol:>9} {tf:>3}: [FAIL] {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
