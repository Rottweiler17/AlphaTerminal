"""Empirical analog engine ("Model 4"): outcomes of the most similar historical candidates.

Only candidates whose trade had already *exited* before the evaluation bar are eligible,
so a historical replay never sees outcomes from its own future.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

# Robust, scale-free descriptors that define "the same kind of situation".
ANALOG_FEATURES = [
    "atr_z",
    "efficiency_ratio",
    "hurst",
    "premium_discount",
    "vwap_z",
    "trend",
    "4h_trend",
    "1h_trend",
    "4h_premium_discount",
    "4h_hurst",
    "d1_atr_z",
    "sig_risk_atr",
    "tod_sin",
    "tod_cos",
]


@dataclass
class AnalogResult:
    r_net: np.ndarray
    mae_r: np.ndarray
    mfe_r: np.ndarray
    matched_on: str


def find_analogs(
    history: pl.DataFrame,
    query: dict[str, float],
    side: int,
    setup: str | None,
    before: datetime,
    k: int = 100,
    min_pool: int = 30,
) -> AnalogResult:
    pool = history.filter((pl.col("exit_utc") < before) & (pl.col("side") == side))
    matched_on = "side"
    if setup and setup != "manual":
        same = pool.filter(pl.col("setup") == setup)
        if same.height >= min_pool:
            pool, matched_on = same, f"side+setup({setup})"
    if pool.height == 0:
        empty = np.array([])
        return AnalogResult(empty, empty, empty, matched_on)

    cols = [c for c in ANALOG_FEATURES if c in pool.columns and query.get(c) is not None]
    if cols:
        x = pool.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
        sd[sd == 0] = 1.0
        z = np.nan_to_num((x - mu) / sd)
        q = np.nan_to_num((np.array([query[c] for c in cols], dtype=float) - mu) / sd)
        dist = np.sqrt(((z - q) ** 2).sum(axis=1))
        idx = np.argsort(dist)[: min(k, pool.height)]
        pool = pool[idx]
        matched_on += f" | kNN on {len(cols)} features"
    return AnalogResult(
        pool["r_net"].to_numpy(),
        pool["mae_r"].to_numpy(),
        pool["mfe_r"].to_numpy(),
        matched_on,
    )
