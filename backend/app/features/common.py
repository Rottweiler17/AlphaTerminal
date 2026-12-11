"""Shared, strictly causal feature helpers.

Every function here maps a bar-sorted OHLCV frame to columns whose value at row t depends
only on rows <= t. Multi-timeframe joins use the higher-timeframe bar's *close* time.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import (
    TIMEFRAME_MINUTES,
    SessionCalendar,
    bucket_label_expr,
    trading_day_end_utc,
)
from backend.app.quality.ohlcv import missing_bars_before_each_row

EPS = 1e-12


def true_range() -> pl.Expr:
    prev_close = pl.col("close").shift(1)
    return pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )


def wilder_atr(period: int = 14) -> pl.Expr:
    return true_range().ewm_mean(alpha=1.0 / period, adjust=False, min_samples=period)


def safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.abs() > EPS).then(num / den).otherwise(None)


def trading_date_expr(calendar: SessionCalendar) -> pl.Expr:
    """Trading date (pl.Date) of each bar under the instrument calendar."""
    return bucket_label_expr(Timeframe.D1, calendar).dt.date()


def bar_close_time(timeframe: Timeframe, calendar: SessionCalendar) -> pl.Expr:
    """UTC instant at which each bar is complete (and its values become knowable)."""
    if timeframe == Timeframe.D1:
        return pl.col("timestamp_utc").map_elements(
            lambda ts: trading_day_end_utc(ts.date(), calendar),
            return_dtype=pl.Datetime("us", "UTC"),
        )
    return pl.col("timestamp_utc") + timedelta(minutes=TIMEFRAME_MINUTES[timeframe])


def join_higher_timeframe(
    ltf: pl.DataFrame,
    ltf_tf: Timeframe,
    htf: pl.DataFrame,
    htf_tf: Timeframe,
    columns: list[str],
    calendar: SessionCalendar,
    prefix: str,
) -> pl.DataFrame:
    """As-of join HTF feature columns onto LTF rows using only *completed* HTF bars."""
    right = (
        htf.with_columns(bar_close_time(htf_tf, calendar).alias("_avail"))
        .select("_avail", *[pl.col(c).alias(f"{prefix}{c}") for c in columns])
        .sort("_avail")
    )
    left = ltf.with_columns(bar_close_time(ltf_tf, calendar).alias("_ltf_close")).sort("_ltf_close")
    joined = left.join_asof(right, left_on="_ltf_close", right_on="_avail", strategy="backward")
    return joined.drop("_ltf_close", "_avail").sort("timestamp_utc")


def data_ok_flag(
    df: pl.DataFrame, timeframe: Timeframe, calendar: SessionCalendar, lookback: int
) -> pl.Series:
    """True when no expected bars were missing within the last ``lookback`` bars."""
    missing = missing_bars_before_each_row(df["timestamp_utc"], timeframe, calendar)
    window = np.convolve(missing > 0, np.ones(lookback, dtype=np.int64))[: len(missing)]
    return pl.Series("data_ok", window == 0)
