from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from backend.app.backtest.engine import CostModel, PathData  # noqa: E402
from backend.app.core.config import settings  # noqa: E402
from backend.app.domain.instruments import get_instrument  # noqa: E402
from backend.app.domain.market_data import Timeframe  # noqa: E402
from backend.app.domain.sessions import TIMEFRAME_MINUTES  # noqa: E402
from backend.app.features.pipeline import FeatureStore  # noqa: E402
from backend.app.ml.dataset import (  # noqa: E402
    build_meta_dataset,
    meta_feature_columns,
    model_feature_columns,
)
from backend.app.ml.meta_model import fit_meta, shap_importance, walk_forward  # noqa: E402
from backend.app.ml.validation import deflated_sharpe_ratio  # noqa: E402
from backend.app.storage.parquet_store import ParquetMarketStore  # noqa: E402

DEFAULT_JOBS = ["XAUUSD:5m", "XAUUSD:15m", "NAS100:5m", "EURUSD:5m", "GBPUSD:5m"]
VALIDATION = {"min_dsr": 0.95, "min_auc": 0.55}  # plus positive sequential OOS expectancy
N_TRIALS = 25 + 2 * 5  # zoo configurations + meta models evaluated, for DSR deflation


def non_overlapping(rows: pl.DataFrame) -> pl.DataFrame:
    """Apply one-position-at-a-time to taken OOS candidates (time ordered)."""
    keep, busy = [], None
    for i, (entry, exit_) in enumerate(rows.select("entry_utc", "exit_utc").iter_rows()):
        if busy is None or entry >= busy:
            keep.append(i)
            busy = exit_
    return rows[keep]


def main() -> int:
    parser = argparse.ArgumentParser(description="Purged walk-forward meta-labeling")
    parser.add_argument("jobs", nargs="*")
    parser.add_argument("--min-edge", type=float, default=0.05)
    args = parser.parse_args()
    store = ParquetMarketStore(settings.parquet_root)
    fstore = FeatureStore(settings.features_root)
    report = {}
    for job in args.jobs or DEFAULT_JOBS:
        t0 = time.perf_counter()
        symbol, tf = job.split(":")
        spec = get_instrument(symbol)
        feats = fstore.read(symbol, tf)
        path = PathData(store.read_partition(symbol, "1m"))
        ds = build_meta_dataset(
            feats, path, CostModel.for_instrument(spec), TIMEFRAME_MINUTES[Timeframe(tf)]
        )
        cols = meta_feature_columns(ds, model_feature_columns(feats))
        cache = settings.models_root / "datasets"
        cache.mkdir(parents=True, exist_ok=True)
        ds.write_parquet(cache / f"{symbol}_{tf}.parquet")
        print(
            f"\n=== {job}: {ds.height:,} candidates, {len(cols)} features, "
            f"base win {ds['y'].mean():.1%}, base E {ds['r_net'].mean():+.3f}R"
        )
        job_report = {"candidates": ds.height, "features": len(cols)}
        trial_srs = [
            g["r_net"].mean() / g["r_net"].std()
            for _, g in ds.group_by("setup")
            if g.height > 30 and g["r_net"].std() > 0
        ]
        for kind in ("logreg", "lgbm"):
            res = walk_forward(ds, cols, kind=kind, min_edge_r=args.min_edge)
            m = res.metrics
            taken = res.oos.filter(pl.col("taken")).sort("entry_utc")
            seq = non_overlapping(taken) if taken.height else taken
            dsr = (
                deflated_sharpe_ratio(seq["r_net"].to_numpy(), N_TRIALS, float(np.var(trial_srs)))
                if seq.height > 2
                else {}
            )
            m["sequential_trades"] = seq.height
            m["sequential_expectancy_r"] = (
                round(float(seq["r_net"].mean()), 4) if seq.height else None
            )
            m["sequential_total_r"] = round(float(seq["r_net"].sum()), 2) if seq.height else None
            m["dsr"] = {k: round(v, 4) for k, v in dsr.items()}
            job_report[kind] = {"metrics": m, "folds": res.folds}
            print(
                f"  {kind:<6} AUC={m.get('auc')} Brier={m.get('brier')} "
                f"(base {m.get('brier_base_rate')}) "
                f"| OOS base E={m.get('base_expectancy_r'):+.3f}R "
                f"-> taken {m.get('taken')}/{m.get('oos_candidates')} "
                f"E={m.get('taken_expectancy_r')} (rejected E={m.get('rejected_expectancy_r')}) "
                f"| 1-pos: n={seq.height} E={m['sequential_expectancy_r']} "
                f"total={m['sequential_total_r']}R DSR={m['dsr'].get('dsr')}"
            )
            yearly = (
                res.oos.with_columns(pl.col("entry_utc").dt.year().alias("yr"))
                .group_by("yr")
                .agg(
                    pl.col("r_net").mean().round(3).alias("base"),
                    pl.col("r_net").filter(pl.col("taken")).mean().round(3).alias("taken"),
                    pl.col("taken").sum().alias("n"),
                )
                .sort("yr")
            )
            print(
                "        by year (base | taken, n): "
                + "  ".join(
                    f"{y}:{b:+.2f}|{t if t is None else f'{t:+.2f}'},{n}"
                    for y, b, t, n in yearly.iter_rows()
                )
            )

        # Final model on all data (for live scoring) + attribution.
        x = ds.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
        entry = ds["entry_utc"].dt.replace_time_zone(None).to_numpy()
        exit_ = ds["exit_utc"].dt.replace_time_zone(None).to_numpy()
        final = fit_meta(
            "lgbm",
            x,
            ds["y"].to_numpy(),
            ds["r_net"].to_numpy(),
            entry,
            exit_,
            np.arange(ds.height),
            cols,
        )
        top = shap_importance(final, x)
        print("  top SHAP: " + ", ".join(f"{n}={v}" for n, v in top[:8]))
        job_report["shap_top"] = top
        lg = job_report["lgbm"]["metrics"]
        validated = bool(
            (lg.get("dsr", {}).get("dsr") or 0) >= VALIDATION["min_dsr"]
            and (lg.get("auc") or 0) >= VALIDATION["min_auc"]
            and (lg.get("sequential_expectancy_r") or -1) > 0
        )
        job_report["validated"] = validated
        print(f"  promotion gate {VALIDATION}: {'VALIDATED' if validated else 'RESEARCH ONLY'}")
        out = settings.models_root / f"meta_{symbol}_{tf}_lgbm"
        out.mkdir(parents=True, exist_ok=True)
        final.model.save_model(str(out / "model.txt"))
        joblib.dump(final.calibrator, out / "calibrator.joblib")
        (out / "meta.json").write_text(
            json.dumps(
                {
                    "symbol": symbol,
                    "timeframe": tf,
                    "kind": "lgbm",
                    "features": cols,
                    "avg_win_r": final.avg_win_r,
                    "avg_loss_r": final.avg_loss_r,
                    "min_edge_r": args.min_edge,
                    "walk_forward": job_report,
                },
                indent=2,
                default=str,
            ),
            "utf-8",
        )
        report[job] = job_report
        print(f"  ({time.perf_counter() - t0:.0f}s) model -> {out}")
    (settings.models_root / "meta_report.json").write_text(
        json.dumps(report, indent=2, default=str), "utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
