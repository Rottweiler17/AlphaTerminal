"""Purged walk-forward splits and overfitting statistics (Deflated Sharpe Ratio)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Fold:
    test_start: datetime
    test_end: datetime
    train_idx: np.ndarray
    test_idx: np.ndarray


def _add_months(dt: datetime, months: int) -> datetime:
    y, m = divmod(dt.month - 1 + months, 12)
    return dt.replace(year=dt.year + y, month=m + 1, day=1)


def purged_walk_forward(
    entry: np.ndarray,
    exit_: np.ndarray,
    test_months: int = 6,
    min_train_months: int = 24,
    embargo: timedelta = timedelta(days=1),
) -> list[Fold]:
    """Expanding-window folds. A training event is kept only if it *exited* before the
    test window starts minus the embargo, so no label overlaps the test period."""
    entry_dt = [e.astype("datetime64[us]").item() for e in entry]
    exit_dt = [e.astype("datetime64[us]").item() for e in exit_]
    first = min(entry_dt)
    start = _add_months(first.replace(day=1), min_train_months)
    last = max(entry_dt)
    entry_a = np.array(entry_dt, dtype="datetime64[us]")
    exit_a = np.array(exit_dt, dtype="datetime64[us]")
    folds = []
    while start <= last:
        end = _add_months(start, test_months)
        s64, e64 = np.datetime64(start, "us"), np.datetime64(end, "us")
        test = np.nonzero((entry_a >= s64) & (entry_a < e64))[0]
        train = np.nonzero(exit_a < s64 - np.timedelta64(embargo))[0]
        if len(test) and len(train):
            folds.append(Fold(start, end, train, test))
        start = end
    return folds


def time_split_purged(
    entry: np.ndarray, exit_: np.ndarray, idx: np.ndarray, holdout_frac: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``idx`` (time-ordered) into fit/calibration parts, purging overlap."""
    order = idx[np.argsort(entry[idx])]
    cut = int(len(order) * (1 - holdout_frac))
    calib = order[cut:]
    if len(calib) == 0:
        return order, order[:0]
    cal_start = entry[calib].min()
    fit = order[:cut]
    fit = fit[exit_[fit] < cal_start]
    return fit, calib


def deflated_sharpe_ratio(
    returns: np.ndarray, n_trials: int, trial_sharpe_var: float
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014). Per-observation Sharpe, deflated for selection among
    ``n_trials`` configurations whose Sharpe ratios have variance ``trial_sharpe_var``."""
    r = np.asarray(returns, dtype=float)
    t = len(r)
    if t < 3 or r.std(ddof=1) == 0:
        return {"sharpe": float("nan"), "sr0": float("nan"), "dsr": float("nan")}
    sr = r.mean() / r.std(ddof=1)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    gamma = 0.5772156649
    n = max(n_trials, 2)
    sr0 = math.sqrt(max(trial_sharpe_var, 0.0)) * (
        (1 - gamma) * stats.norm.ppf(1 - 1 / n) + gamma * stats.norm.ppf(1 - 1 / (n * math.e))
    )
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    dsr = float(stats.norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))
    return {"sharpe": float(sr), "sr0": float(sr0), "dsr": dsr}
