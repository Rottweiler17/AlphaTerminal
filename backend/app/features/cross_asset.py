"""Cross-asset context: rolling return correlation and SMT divergence against a reference
instrument (e.g. XAUUSD vs EURUSD as an inverse-USD proxy, EURUSD vs GBPUSD).

The reference series is as-of joined on bar timestamps (same timeframe), backward only.
"""

from __future__ import annotations

import polars as pl


def cross_asset_features(
    df: pl.DataFrame,
    ref: pl.DataFrame,
    ref_name: str,
    corr_window: int = 96,
    smt_window: int = 20,
    positively_correlated: bool = True,
) -> pl.DataFrame:
    r = ref.select(
        "timestamp_utc",
        pl.col("high").alias("_rh"),
        pl.col("low").alias("_rl"),
        pl.col("close").alias("_rc"),
    ).sort("timestamp_utc")
    out = df.sort("timestamp_utc").join_asof(
        r, on="timestamp_utc", strategy="backward", tolerance="10m"
    )
    ret = pl.col("close").log().diff()
    rret = pl.col("_rc").log().diff()
    a_hh = pl.col("high") >= pl.col("high").rolling_max(window_size=smt_window)
    a_ll = pl.col("low") <= pl.col("low").rolling_min(window_size=smt_window)
    if positively_correlated:
        b_hh = pl.col("_rh") >= pl.col("_rh").rolling_max(window_size=smt_window)
        b_ll = pl.col("_rl") <= pl.col("_rl").rolling_min(window_size=smt_window)
    else:  # inverse pair: a new high in A should coincide with a new low in B
        b_hh = pl.col("_rl") <= pl.col("_rl").rolling_min(window_size=smt_window)
        b_ll = pl.col("_rh") >= pl.col("_rh").rolling_max(window_size=smt_window)
    return out.with_columns(
        pl.rolling_corr(ret, rret, window_size=corr_window).alias(f"corr_{ref_name}"),
        # Bearish SMT: A makes a new high that the reference fails to confirm.
        (a_hh & ~b_hh).fill_null(False).alias(f"smt_bear_{ref_name}"),
        (a_ll & ~b_ll).fill_null(False).alias(f"smt_bull_{ref_name}"),
    ).drop("_rh", "_rl", "_rc")
