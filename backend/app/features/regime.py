"""Quantitative regime features: volatility level/percentile, trend efficiency, Hurst."""

from __future__ import annotations

import math

import polars as pl

from backend.app.features.common import safe_div, wilder_atr

HURST_LAGS = (1, 2, 4, 8, 16)


def _variance_ratio_hurst(window: int) -> pl.Expr:
    """Rolling Hurst exponent from the scaling of k-bar return dispersion: std(k) ~ k^H.

    Closed-form OLS slope of log std(sum of k returns) on log k over ``HURST_LAGS``.
    H > 0.5 trending/persistent, H < 0.5 mean-reverting, ~0.5 random walk.
    """
    r = pl.col("close").log().diff()
    xs = [math.log(k) for k in HURST_LAGS]
    x_mean = sum(xs) / len(xs)
    sxx = sum((x - x_mean) ** 2 for x in xs)
    log_stds = [
        r.rolling_sum(window_size=k).rolling_std(window_size=window).log() for k in HURST_LAGS
    ]
    y_mean = pl.sum_horizontal(log_stds) / len(log_stds)
    return pl.sum_horizontal(
        [(x - x_mean) * (y - y_mean) for x, y in zip(xs, log_stds, strict=True)]
    ) / pl.lit(sxx)


def regime_features(
    df: pl.DataFrame,
    atr_period: int = 14,
    vol_window: int = 96,
    z_window: int = 2000,
    er_window: int = 20,
    hurst_window: int = 256,
) -> pl.DataFrame:
    atr = wilder_atr(atr_period)
    log_atr = atr.log()
    gk_var = 0.5 * (pl.col("high") / pl.col("low")).log().pow(2) - (2 * math.log(2) - 1) * (
        pl.col("close") / pl.col("open")
    ).log().pow(2)
    direction = (pl.col("close") - pl.col("close").shift(er_window)).abs()
    path = pl.col("close").diff().abs().rolling_sum(window_size=er_window)

    return df.with_columns(
        atr.alias("atr"),
        (atr / pl.col("close")).alias("atr_pct"),
        safe_div(
            log_atr - log_atr.rolling_mean(window_size=z_window, min_samples=200),
            log_atr.rolling_std(window_size=z_window, min_samples=200),
        ).alias("atr_z"),
        gk_var.clip(lower_bound=0).rolling_mean(window_size=vol_window).sqrt().alias("gk_vol"),
        safe_div(direction, path).alias("efficiency_ratio"),
        _variance_ratio_hurst(hurst_window).alias("hurst"),
        pl.col("close").log().diff().alias("log_ret"),
    )
