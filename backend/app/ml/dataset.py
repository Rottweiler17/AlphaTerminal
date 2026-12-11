"""Meta-labeling dataset: one row per candidate signal, labelled by its simulated outcome.

Each candidate is simulated independently (no one-position filter) with full costs, so the
label is the triple-barrier outcome of *that* setup: stop, target or time exit, net of
spread, slippage and commission. Features are the scale-free columns of the feature row
at the signal bar (known at its close) plus the signal's own geometry.
"""

from __future__ import annotations

import math

import polars as pl

from backend.app.backtest.engine import CostModel, PathData, run_backtest
from backend.app.strategies.zoo import STRATEGIES

_SESSION_LEVELS = {
    f"{s}_{hl}" for s in ("asia", "london", "ny_am", "orb15", "morning") for hl in ("high", "low")
}
# Price-scaled or bookkeeping columns: never model inputs.
EXCLUDE = _SESSION_LEVELS | {
    "open",
    "high",
    "low",
    "close",
    "volume",
    "spread",
    "atr",
    "gk_vol",
    "vwap",
    "vwap_std",
    "last_swing_high",
    "last_swing_low",
    "pdh",
    "pdl",
    "pd_poc",
    "pd_vah",
    "pd_val",
    "d1_atr",
    "data_ok",
    "swing_high_confirmed",
    "swing_low_confirmed",
}
SETUPS = list(STRATEGIES)


def model_feature_columns(features: pl.DataFrame) -> list[str]:
    cols = []
    for name, dtype in features.schema.items():
        if name in EXCLUDE or name == "timestamp_utc":
            continue
        if dtype.is_numeric() or dtype == pl.Boolean:
            cols.append(name)
    return cols


def build_meta_dataset(
    features: pl.DataFrame,
    path: PathData,
    costs: CostModel,
    bar_minutes: int,
    strategies: list[str] | None = None,
) -> pl.DataFrame:
    feat_cols = model_feature_columns(features)
    frames = []
    for name in strategies or SETUPS:
        strat = STRATEGIES[name]
        signals = strat.fn(features, strat.params)
        if not signals:
            continue
        trades = run_backtest(signals, bar_minutes, path, costs, one_position=False)
        if trades.height:
            frames.append(trades.with_columns(pl.lit(name).alias("setup")))
    if not frames:
        raise ValueError("No candidate signals produced")
    trades = pl.concat(frames)

    feats = features.select(pl.col("timestamp_utc").alias("signal_utc"), "close", "atr", *feat_cols)
    ny = pl.col("signal_utc").dt.convert_time_zone("America/New_York")
    minute = ny.dt.hour().cast(pl.Float64) * 60 + ny.dt.minute().cast(pl.Float64)
    ds = trades.join(feats, on="signal_utc", how="inner").with_columns(
        ((pl.col("close") - pl.col("stop")).abs() / pl.col("atr")).alias("sig_risk_atr"),
        (
            (pl.col("target") - pl.col("close")).abs() / (pl.col("close") - pl.col("stop")).abs()
        ).alias("sig_rr"),
        (
            pl.lit(costs.spread + 2 * costs.slippage) / (pl.col("close") - pl.col("stop")).abs()
        ).alias("sig_cost_share"),
        (2 * math.pi * minute / 1440).sin().alias("tod_sin"),
        (2 * math.pi * minute / 1440).cos().alias("tod_cos"),
        ny.dt.weekday().cast(pl.Int8).alias("weekday"),
        *[(pl.col("setup") == s).alias(f"setup_{s}") for s in SETUPS],
        (pl.col("r_net") > 0).cast(pl.Int8).alias("y"),
    )
    return ds.drop("close", "atr").sort("signal_utc")


def meta_feature_columns(ds: pl.DataFrame, feature_cols: list[str]) -> list[str]:
    extra = [
        "side",
        "sig_risk_atr",
        "sig_rr",
        "sig_cost_share",
        "tod_sin",
        "tod_cos",
        "weekday",
        *[f"setup_{s}" for s in SETUPS],
    ]
    return [c for c in feature_cols + extra if c in ds.columns]
