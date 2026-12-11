"""Fair value gaps (3-bar imbalances) with causal mitigation tracking.

Bullish FVG confirmed at bar t when low[t] > high[t-2]: zone [high[t-2], low[t]].
Bearish FVG when high[t] < low[t-2]: zone [high[t], low[t-2]].
A zone is *mitigated* once price trades through its far edge; it stops being tracked then.
"""

from __future__ import annotations

import numpy as np
import polars as pl

MAX_ACTIVE = 30


def fvg_features(df: pl.DataFrame, min_size_atr: float = 0.1, max_age: int = 500) -> pl.DataFrame:
    """Requires an ``atr`` column. Distances are in ATR units (positive = zone away from price)."""
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr = df["atr"].fill_null(np.nan).to_numpy()
    n = len(close)

    new_bull = np.zeros(n, dtype=bool)
    new_bear = np.zeros(n, dtype=bool)
    bull_dist = np.full(n, np.nan)  # close - top of nearest unmitigated bull FVG below price
    bear_dist = np.full(n, np.nan)  # bottom of nearest unmitigated bear FVG above - close
    in_bull = np.zeros(n, dtype=bool)
    in_bear = np.zeros(n, dtype=bool)
    n_bull = np.zeros(n, dtype=np.int16)
    n_bear = np.zeros(n, dtype=np.int16)

    bulls: list[tuple[float, float, int]] = []  # (bottom, top, created_at)
    bears: list[tuple[float, float, int]] = []
    for t in range(n):
        a = atr[t]
        # Mitigation / ageing using this bar's range (known at its close).
        bulls = [z for z in bulls if low[t] > z[0] and t - z[2] <= max_age]
        bears = [z for z in bears if high[t] < z[1] and t - z[2] <= max_age]
        if t >= 2 and not np.isnan(a) and a > 0:
            if low[t] > high[t - 2] and (low[t] - high[t - 2]) >= min_size_atr * a:
                bulls.append((high[t - 2], low[t], t))
                new_bull[t] = True
            if high[t] < low[t - 2] and (low[t - 2] - high[t]) >= min_size_atr * a:
                bears.append((high[t], low[t - 2], t))
                new_bear[t] = True
        bulls = bulls[-MAX_ACTIVE:]
        bears = bears[-MAX_ACTIVE:]
        c = close[t]
        below = [z for z in bulls if z[0] <= c]
        if below:
            top = max(below, key=lambda z: z[1])
            bull_dist[t] = max(c - top[1], 0.0) / a if a > 0 else np.nan
            in_bull[t] = top[0] <= c <= top[1]
        above = [z for z in bears if z[1] >= c]
        if above:
            bottom = min(above, key=lambda z: z[0])
            bear_dist[t] = max(bottom[0] - c, 0.0) / a if a > 0 else np.nan
            in_bear[t] = bottom[0] <= c <= bottom[1]
        n_bull[t] = len(bulls)
        n_bear[t] = len(bears)

    return df.with_columns(
        pl.Series("fvg_new_bull", new_bull),
        pl.Series("fvg_new_bear", new_bear),
        pl.Series("fvg_bull_dist_atr", bull_dist).fill_nan(None),
        pl.Series("fvg_bear_dist_atr", bear_dist).fill_nan(None),
        pl.Series("in_bull_fvg", in_bull),
        pl.Series("in_bear_fvg", in_bear),
        pl.Series("fvg_bull_active", n_bull),
        pl.Series("fvg_bear_active", n_bear),
    )
