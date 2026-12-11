"""Meta-labeling pipeline: purging guarantees, DSR sanity, and power to detect a real edge."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from backend.app.ml.meta_model import walk_forward
from backend.app.ml.validation import (
    deflated_sharpe_ratio,
    purged_walk_forward,
    time_split_purged,
)


def _synthetic(n: int = 6000, signal: float = 0.0, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2019, 1, 1)
    entry = [t0 + timedelta(hours=8 * i) for i in range(n)]
    exit_ = [e + timedelta(hours=int(rng.integers(1, 30))) for e in entry]
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # P(win) = 1/3 baseline, shifted by the planted feature.
    logit = np.log(0.5) + signal * x1
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(np.int8)
    r = np.where(y == 1, 2.0, -1.0) - 0.05
    return pl.DataFrame(
        {
            "signal_utc": entry,
            "entry_utc": entry,
            "exit_utc": exit_,
            "setup": "s",
            "side": 1,
            "x1": x1,
            "x2": x2,
            "y": y,
            "r_net": r,
        }
    ).with_columns(pl.col("signal_utc", "entry_utc", "exit_utc").dt.replace_time_zone("UTC"))


def test_purged_walk_forward_never_trains_on_overlapping_labels() -> None:
    ds = _synthetic(3000)
    entry = ds["entry_utc"].dt.replace_time_zone(None).to_numpy()
    exit_ = ds["exit_utc"].dt.replace_time_zone(None).to_numpy()
    folds = purged_walk_forward(entry, exit_, test_months=6, min_train_months=12)
    assert len(folds) >= 2
    for f in folds:
        test_start = np.datetime64(f.test_start, "us")
        assert (exit_[f.train_idx] < test_start - np.timedelta64(1, "D")).all()
        assert (entry[f.test_idx] >= test_start).all()
        fit, cal = time_split_purged(entry, exit_, f.train_idx)
        assert (exit_[fit] < entry[cal].min()).all()


def test_pipeline_detects_a_planted_edge_and_not_a_fake_one() -> None:
    real = walk_forward(
        _synthetic(signal=1.0, seed=1),
        ["x1", "x2"],
        kind="lgbm",
        test_months=6,
        min_train_months=12,
    )
    assert real.metrics["auc"] > 0.65
    assert real.metrics["taken_expectancy_r"] > real.metrics["base_expectancy_r"] + 0.1

    noise = walk_forward(
        _synthetic(signal=0.0, seed=2),
        ["x1", "x2"],
        kind="lgbm",
        test_months=6,
        min_train_months=12,
    )
    assert abs(noise.metrics["auc"] - 0.5) < 0.04


def test_deflated_sharpe_penalises_many_trials() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.05, 1.0, 500)
    one = deflated_sharpe_ratio(r, n_trials=2, trial_sharpe_var=0.002)
    many = deflated_sharpe_ratio(r, n_trials=500, trial_sharpe_var=0.002)
    assert many["dsr"] < one["dsr"]
    assert 0.0 <= many["dsr"] <= 1.0
