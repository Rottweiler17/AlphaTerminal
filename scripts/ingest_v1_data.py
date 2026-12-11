from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import settings  # noqa: E402
from backend.app.core.logging import configure_logging  # noqa: E402
from backend.app.domain.market_data import DataQualitySummary  # noqa: E402
from backend.app.ingestion.recipes import RECIPES, run_recipe  # noqa: E402
from backend.app.storage.parquet_store import ParquetMarketStore  # noqa: E402


def _fmt(qa: DataQualitySummary) -> str:
    return (
        f"{qa.total_rows:,} rows | coverage={qa.coverage_pct}% | "
        f"gaps={qa.gap_count} ({qa.missing_bars:,} bars) | spikes={qa.spike_count} | "
        f"dropped={qa.dropped_rows}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild AlphaTerminal datasets from recipes")
    parser.add_argument("symbols", nargs="*", help=f"Default: all of {list(RECIPES)}")
    args = parser.parse_args()
    configure_logging("INFO")
    store = ParquetMarketStore(settings.parquet_root)
    failures = 0
    for symbol in args.symbols or list(RECIPES):
        print(f"== {symbol} ({RECIPES[symbol.upper()].kind})")
        try:
            for tf, qa in run_recipe(symbol, store, settings).items():
                print(f"   {tf:>3}: {_fmt(qa)}")
        except Exception as exc:  # report and continue with the next symbol
            failures += 1
            print(f"   [FAIL] {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
