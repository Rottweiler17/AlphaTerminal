"""Exchange session calendars and session-aware bar bucketing.

Conventions (used everywhere in AlphaTerminal):

* Intraday bars are **left-labelled in UTC**: ``timestamp_utc`` is the bar's open time.
  Buckets are aligned to the instrument's ``bar_anchor_local`` wall-clock time
  (e.g. 17:00 New York for gold, so H4 bars open at 17/21/01/05/09/13 NY time;
  09:15 IST for NSE, so H1 bars open at 09:15, 10:15, ...).
* Daily bars are labelled by **trading date at 00:00 UTC**. The trading day ends at
  ``trading_day_end_local`` (17:00 New York for gold/NQ/DXY), so the Sunday-evening
  open belongs to Monday and there are no Sunday stub candles. A D1 bar labelled
  ``D 00:00 UTC`` is only complete after that day's session close: features must use
  the *previous* daily bar (``shift(1)``) to stay free of lookahead bias.
* Exchange holidays are not modelled yet; holiday closures surface as data gaps.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import BaseModel, Field

from backend.app.domain.market_data import Timeframe

TIMEFRAME_MINUTES: dict[Timeframe, int] = {
    Timeframe.M1: 1,
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.H1: 60,
    Timeframe.H4: 240,
    Timeframe.D1: 1440,
}

_POLARS_EVERY: dict[Timeframe, str] = {
    Timeframe.M5: "5m",
    Timeframe.M15: "15m",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
}

OHLCV_COLUMNS = [
    "symbol",
    "timeframe",
    "timestamp_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
    "spread",
]


def ensure_spread_column(df: pl.DataFrame) -> pl.DataFrame:
    """Add a null ``spread`` (price units) column for sources that carry no spread."""
    if "spread" in df.columns:
        return df.with_columns(pl.col("spread").cast(pl.Float64))
    return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("spread"))


def hhmm_to_minutes(value: str) -> int:
    hours, minutes = value.split(":")
    total = int(hours) * 60 + int(minutes)
    if not 0 <= total <= 1440:
        raise ValueError(f"Invalid HH:MM value: {value}")
    return total


class SessionWindow(BaseModel):
    """One trading window in exchange-local wall-clock time."""

    weekday: int = Field(ge=0, le=6, description="0=Monday ... 6=Sunday")
    start: str = Field(description="Local HH:MM")
    end: str = Field(description="Local HH:MM, 24:00 allowed")


class SessionEra(BaseModel):
    """Historical session schedule in force for local dates before ``until``."""

    until: date
    windows: list[SessionWindow]
    note: str = ""


class SessionCalendar(BaseModel):
    timezone: str = "UTC"
    trading_day_end_local: str = "00:00"
    bar_anchor_local: str = "00:00"
    windows: list[SessionWindow] = Field(default_factory=list)
    history: list[SessionEra] = Field(
        default_factory=list, description="Older schedules (e.g. broker session changes)"
    )

    def windows_on(self, local_day: date) -> list[SessionWindow]:
        for era in sorted(self.history, key=lambda e: e.until):
            if local_day < era.until:
                return era.windows
        return self.windows


def overnight_week(open_local: str, close_local: str) -> list[SessionWindow]:
    """Sunday-open / Friday-close markets with a daily break (spot metals, CME Globex)."""
    windows = [SessionWindow(weekday=6, start=open_local, end="24:00")]
    for day in range(4):
        windows.append(SessionWindow(weekday=day, start="00:00", end=close_local))
        windows.append(SessionWindow(weekday=day, start=open_local, end="24:00"))
    windows.append(SessionWindow(weekday=4, start="00:00", end=close_local))
    return windows


def all_week() -> list[SessionWindow]:
    """24/7 markets (crypto)."""
    return [SessionWindow(weekday=d, start="00:00", end="24:00") for d in range(7)]


def weekday_session(start_local: str, end_local: str) -> list[SessionWindow]:
    """Monday-Friday single daily session (cash equity/index markets)."""
    return [SessionWindow(weekday=d, start=start_local, end=end_local) for d in range(5)]


def _day_shift_minutes(calendar: SessionCalendar) -> int:
    return (1440 - hhmm_to_minutes(calendar.trading_day_end_local)) % 1440


def trading_date_of(ts_utc: datetime, calendar: SessionCalendar) -> date:
    """Trading date a UTC instant belongs to under the calendar's day-end convention."""
    aware = ts_utc if ts_utc.tzinfo else ts_utc.replace(tzinfo=UTC)
    local = aware.astimezone(ZoneInfo(calendar.timezone)).replace(tzinfo=None)
    return (local + timedelta(minutes=_day_shift_minutes(calendar))).date()


def _local_naive(col: str, calendar: SessionCalendar) -> pl.Expr:
    return pl.col(col).dt.convert_time_zone(calendar.timezone).dt.replace_time_zone(None)


def bucket_label_expr(timeframe: Timeframe, calendar: SessionCalendar) -> pl.Expr:
    """Expression giving each row's bar label (UTC) for ``timeframe``."""
    local = _local_naive("timestamp_utc", calendar)
    if timeframe == Timeframe.D1:
        shifted = local + pl.duration(minutes=_day_shift_minutes(calendar))
        return shifted.dt.date().cast(pl.Datetime("us")).dt.replace_time_zone("UTC")

    anchored = local - pl.duration(minutes=hhmm_to_minutes(calendar.bar_anchor_local))
    position_in_bar = anchored - anchored.dt.truncate(_POLARS_EVERY[timeframe])
    # Subtracting the offset into the bar from the true UTC instant is DST-safe.
    return pl.col("timestamp_utc") - position_in_bar


def resample_ohlcv(
    df_1m: pl.DataFrame,
    timeframe: Timeframe,
    calendar: SessionCalendar | None = None,
) -> pl.DataFrame:
    """Aggregate M1 OHLCV into ``timeframe`` bars using session-aware buckets."""
    ordered = ensure_spread_column(df_1m).sort("timestamp_utc")
    if timeframe == Timeframe.M1:
        return ordered
    cal = calendar or SessionCalendar()
    out = (
        ordered.with_columns(bucket_label_expr(timeframe, cal).alias("_bucket"))
        .group_by("_bucket", maintain_order=True)
        .agg(
            pl.col("symbol").first(),
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("source").first(),
            pl.col("spread").mean(),  # nulls (unknown spread) are ignored
        )
        .with_columns(
            pl.col("_bucket").alias("timestamp_utc"),
            pl.lit(timeframe.value).alias("timeframe"),
        )
        .select(OHLCV_COLUMNS)
        .sort("timestamp_utc")
    )
    return _drop_incomplete_last_bar(out, ordered["timestamp_utc"][-1], timeframe, cal)


def _drop_incomplete_last_bar(
    bars: pl.DataFrame, last_source_ts: datetime, timeframe: Timeframe, calendar: SessionCalendar
) -> pl.DataFrame:
    """Drop the final bar if the M1 source ends before that bar's period is over."""
    if bars.is_empty():
        return bars
    data_end = last_source_ts + timedelta(minutes=1)
    label: datetime = bars["timestamp_utc"][-1]
    if timeframe == Timeframe.D1:
        bar_end = trading_day_end_utc(label.date(), calendar)
    else:
        bar_end = label + timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    # Complete if no trading time remained between the end of the data and the bar's end
    # (covers both "data ran past the bar" and "session closed early, e.g. Friday").
    complete = expected_trading_minutes(data_end, bar_end, calendar) == 0
    return bars if complete else bars.head(bars.height - 1)


def trading_day_end_utc(trading_date: date, calendar: SessionCalendar) -> datetime:
    """UTC instant at which ``trading_date`` ends (its day-end boundary)."""
    local_end = datetime(trading_date.year, trading_date.month, trading_date.day) + timedelta(
        minutes=1440 - _day_shift_minutes(calendar)
    )
    return local_end.replace(tzinfo=ZoneInfo(calendar.timezone)).astimezone(UTC)


def expected_trading_minutes(
    start_utc: datetime, end_utc: datetime, calendar: SessionCalendar
) -> int:
    """Minutes inside [start_utc, end_utc) during which the market should be open."""
    if end_utc <= start_utc:
        return 0
    if not calendar.windows:
        return int((end_utc - start_utc).total_seconds() // 60)

    tz = ZoneInfo(calendar.timezone)
    start = start_utc.astimezone(tz).replace(tzinfo=None)
    end = end_utc.astimezone(tz).replace(tzinfo=None)
    total = 0.0
    day = start.date()
    while day <= end.date():
        midnight = datetime(day.year, day.month, day.day)
        todays = [
            (hhmm_to_minutes(w.start), hhmm_to_minutes(w.end))
            for w in calendar.windows_on(day)
            if w.weekday == day.weekday()
        ]
        for w_start, w_end in todays:
            lo = max(start, midnight + timedelta(minutes=w_start))
            hi = min(end, midnight + timedelta(minutes=w_end))
            if hi > lo:
                total += (hi - lo).total_seconds() / 60
        day += timedelta(days=1)
    return int(total)
