from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402

from backend.app.backtest.engine import CostModel, PathData, run_backtest  # noqa: E402
from backend.app.backtest.metrics import breakdown, summarize  # noqa: E402
from backend.app.core.config import settings  # noqa: E402
from backend.app.domain.instruments import get_instrument  # noqa: E402
from backend.app.domain.market_data import Timeframe  # noqa: E402
from backend.app.domain.sessions import TIMEFRAME_MINUTES  # noqa: E402
from backend.app.features.pipeline import FeatureStore  # noqa: E402
from backend.app.storage.parquet_store import ParquetMarketStore  # noqa: E402
from backend.app.strategies.zoo import STRATEGIES  # noqa: E402

DEFAULT_JOBS = ["XAUUSD:5m", "XAUUSD:15m", "NAS100:5m", "EURUSD:5m", "GBPUSD:5m"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the strategy zoo over feature sets")
    parser.add_argument("jobs", nargs="*", help="SYMBOL:TF, default: %(default)s")
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--spread-mult", type=float, default=1.0)
    args = parser.parse_args()

    store = ParquetMarketStore(settings.parquet_root)
    fstore = FeatureStore(settings.features_root)
    run_dir = settings.data_root / "backtests" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for job in args.jobs or DEFAULT_JOBS:
        symbol, tf = job.split(":")
        spec = get_instrument(symbol)
        feats = fstore.read(symbol, tf)
        if spec is None or feats is None:
            print(f"{job}: missing instrument or features")
            continue
        m1 = store.read_partition(symbol, "1m")
        path = PathData(m1 if m1 is not None else store.read_partition(symbol, tf))
        costs = CostModel.for_instrument(spec, spread_mult=args.spread_mult)
        for name in args.strategies.split(","):
            strat = STRATEGIES[name]
            signals = strat.fn(feats, strat.params)
            trades = run_backtest(signals, TIMEFRAME_MINUTES[Timeframe(tf)], path, costs)
            s = summarize(trades)
            zero = summarize(
                run_backtest(
                    signals,
                    TIMEFRAME_MINUTES[Timeframe(tf)],
                    path,
                    CostModel(spread=0.0, stop_slippage_atr=0.0),
                )
            )
            s["frictionless_expectancy_r"] = zero.get("expectancy_r")
            results.append({"symbol": symbol, "tf": tf, "strategy": name, **s})
            if trades.height:
                trades.write_parquet(run_dir / f"{symbol}_{tf}_{name}.parquet")
                by_year = breakdown(trades, pl.col("entry_utc").dt.year().alias("year"))
                yrs = " ".join(
                    f"{y}:{e:+.2f}" for y, e in by_year.select("year", "expectancy_r").iter_rows()
                )
            else:
                yrs = ""
            print(
                f"{symbol:>7} {tf:>3} {name:<17} n={s['trades']:>5} "
                f"win={s.get('win_rate', 0):.1%} E={s.get('expectancy_r', 0):+.3f}R "
                f"no-cost={s.get('frictionless_expectancy_r') or 0:+.3f}R "
                f"PF={s.get('profit_factor')} DD={s.get('max_drawdown_r')}R "
                f"Sh={s.get('sharpe_daily_ann')} cost={s.get('avg_cost_r')}R | {yrs}"
            )
    (run_dir / "summary.json").write_text(
        json.dumps({"spread_mult": args.spread_mult, "results": results}, indent=2, default=str),
        "utf-8",
    )
    print(f"saved -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
