"""Market structure: confirmed swing points, BOS / CHoCH, trend state, premium/discount.

A swing high at bar c needs ``n`` bars on each side, so it is only *known* at bar c + n.
All outputs are placed at the confirmation bar, never at the pivot bar itself.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from backend.app.features.common import safe_div


def _confirmed_pivots(df: pl.DataFrame, n: int) -> pl.DataFrame:
    hi, lo = pl.col("high"), pl.col("low")
    # Evaluated at the pivot bar c (uses c+1..c+n), then shifted forward by n so that the
    # value lands on the confirmation bar; row t therefore only depends on rows <= t.
    is_ph = (hi > hi.shift(1).rolling_max(window_size=n)) & (
        hi >= hi.shift(-n).rolling_max(window_size=n)
    )
    is_pl = (lo < lo.shift(1).rolling_min(window_size=n)) & (
        lo <= lo.shift(-n).rolling_min(window_size=n)
    )
    return df.with_columns(
        is_ph.shift(n).fill_null(False).alias("swing_high_confirmed"),
        is_pl.shift(n).fill_null(False).alias("swing_low_confirmed"),
        hi.shift(n).alias("_pivot_high_level"),
        lo.shift(n).alias("_pivot_low_level"),
    )


def _structure_state_machine(
    close: np.ndarray,
    ph_flag: np.ndarray,
    ph_level: np.ndarray,
    pl_flag: np.ndarray,
    pl_level: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(close)
    trend = np.zeros(n, dtype=np.int8)
    bos_up = np.zeros(n, dtype=bool)
    bos_down = np.zeros(n, dtype=bool)
    choch_up = np.zeros(n, dtype=bool)
    choch_down = np.zeros(n, dtype=bool)
    swing_high = np.full(n, np.nan)
    swing_low = np.full(n, np.nan)

    last_high = np.nan
    last_low = np.nan
    high_broken = True
    low_broken = True
    state = 0
    for t in range(n):
        if ph_flag[t]:
            last_high, high_broken = ph_level[t], False
        if pl_flag[t]:
            last_low, low_broken = pl_level[t], False
        c = close[t]
        if not high_broken and c > last_high:
            high_broken = True
            if state == -1:
                choch_up[t] = True
            else:
                bos_up[t] = True
            state = 1
        elif not low_broken and c < last_low:
            low_broken = True
            if state == 1:
                choch_down[t] = True
            else:
                bos_down[t] = True
            state = -1
        trend[t] = state
        swing_high[t] = last_high
        swing_low[t] = last_low
    return {
        "trend": trend,
        "bos_up": bos_up,
        "bos_down": bos_down,
        "choch_up": choch_up,
        "choch_down": choch_down,
        "last_swing_high": swing_high,
        "last_swing_low": swing_low,
    }


def structure_features(df: pl.DataFrame, swing_n: int = 3) -> pl.DataFrame:
    """Requires an ``atr`` column (see regime_features) for normalised distances."""
    piv = _confirmed_pivots(df, swing_n)
    out = _structure_state_machine(
        piv["close"].to_numpy(),
        piv["swing_high_confirmed"].to_numpy(),
        piv["_pivot_high_level"].fill_null(np.nan).to_numpy(),
        piv["swing_low_confirmed"].to_numpy(),
        piv["_pivot_low_level"].fill_null(np.nan).to_numpy(),
    )
    piv = piv.drop("_pivot_high_level", "_pivot_low_level").with_columns(
        [
            pl.Series(k, v).fill_nan(None) if v.dtype.kind == "f" else pl.Series(k, v)
            for k, v in out.items()
        ]
    )
    rng = pl.col("last_swing_high") - pl.col("last_swing_low")
    return piv.with_columns(
        safe_div(pl.col("close") - pl.col("last_swing_low"), rng)
        .clip(-1.0, 2.0)
        .alias("premium_discount"),  # 0 = range low, 1 = range high, >0.5 premium
        safe_div(pl.col("last_swing_high") - pl.col("close"), pl.col("atr")).alias(
            "dist_swing_high_atr"
        ),
        safe_div(pl.col("close") - pl.col("last_swing_low"), pl.col("atr")).alias(
            "dist_swing_low_atr"
        ),
    )
