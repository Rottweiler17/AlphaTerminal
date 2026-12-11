"""Auction-market features: session VWAP with sigma bands and the previous trading day's
volume profile (POC / VAH / VAL).

Volume here is whatever the feed provides: MT5 tick volume for CFDs (a proxy for traded
volume), and nothing for index/quote series, in which case these features are null.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from backend.app.domain.sessions import SessionCalendar
from backend.app.features.common import safe_div, trading_date_expr

VALUE_AREA = 0.70


def vwap_features(df: pl.DataFrame, calendar: SessionCalendar) -> pl.DataFrame:
    """Session VWAP reset at each trading-day start (cumulative, hence causal)."""
    tp = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    v = pl.col("volume")
    out = df.with_columns(trading_date_expr(calendar).alias("_tday"))
    out = out.with_columns(
        (tp * v).cum_sum().over("_tday").alias("_pv"),
        (tp * tp * v).cum_sum().over("_tday").alias("_ppv"),
        v.cum_sum().over("_tday").alias("_v"),
    )
    vwap = safe_div(pl.col("_pv"), pl.col("_v"))
    var = safe_div(pl.col("_ppv"), pl.col("_v")) - vwap.pow(2)
    out = out.with_columns(vwap.alias("vwap"), var.clip(lower_bound=0).sqrt().alias("vwap_std"))
    return out.with_columns(
        safe_div(pl.col("close") - pl.col("vwap"), pl.col("vwap_std")).alias("vwap_z"),
        safe_div(pl.col("close") - pl.col("vwap"), pl.col("atr")).alias("vwap_dist_atr"),
    ).drop("_tday", "_pv", "_ppv", "_v")


def _profile(highs: np.ndarray, lows: np.ndarray, vols: np.ndarray, bins: int) -> tuple:
    lo, hi = float(lows.min()), float(highs.max())
    if not np.isfinite(lo) or hi <= lo or vols.sum() <= 0:
        return (None, None, None)
    edges = np.linspace(lo, hi, bins + 1)
    hist = np.zeros(bins)
    # Spread each bar's volume uniformly across the bins its range covers.
    lo_idx = np.clip(np.searchsorted(edges, lows, side="right") - 1, 0, bins - 1)
    hi_idx = np.clip(np.searchsorted(edges, highs, side="right") - 1, 0, bins - 1)
    for a, b, vol in zip(lo_idx, hi_idx, vols, strict=True):
        hist[a : b + 1] += vol / (b - a + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    poc = int(np.argmax(hist))
    left, right, total, target = poc, poc, hist[poc], VALUE_AREA * hist.sum()
    while total < target and (left > 0 or right < bins - 1):
        up = hist[right + 1] if right < bins - 1 else -1.0
        down = hist[left - 1] if left > 0 else -1.0
        if up >= down:
            right += 1
            total += up
        else:
            left -= 1
            total += down
    return (float(centers[poc]), float(edges[right + 1]), float(edges[left]))


def prev_day_profile_features(
    df: pl.DataFrame, calendar: SessionCalendar, bins: int = 60
) -> pl.DataFrame:
    """POC/VAH/VAL of the *previous* trading day, joined onto every bar of the next day."""
    out = df.with_columns(trading_date_expr(calendar).alias("_tday"))
    rows = []
    for (tday,), g in out.group_by("_tday", maintain_order=True):
        poc, vah, val = _profile(
            g["high"].to_numpy(), g["low"].to_numpy(), g["volume"].to_numpy(), bins
        )
        rows.append({"_tday": tday, "pd_poc": poc, "pd_vah": vah, "pd_val": val})
    prof = (
        pl.DataFrame(
            rows,
            schema={
                "_tday": pl.Date,
                "pd_poc": pl.Float64,
                "pd_vah": pl.Float64,
                "pd_val": pl.Float64,
            },
        )
        .sort("_tday")
        .with_columns(pl.col("pd_poc", "pd_vah", "pd_val").shift(1))
    )
    out = out.join(prof, on="_tday", how="left").drop("_tday")
    return out.with_columns(
        safe_div(pl.col("close") - pl.col("pd_poc"), pl.col("atr")).alias("pd_poc_dist_atr"),
        pl.when(pl.col("close") > pl.col("pd_vah"))
        .then(1)
        .when(pl.col("close") < pl.col("pd_val"))
        .then(-1)
        .when(pl.col("pd_vah").is_not_null())
        .then(0)
        .cast(pl.Int8)
        .alias("pd_value_position"),  # +1 above value, -1 below, 0 inside
    )
