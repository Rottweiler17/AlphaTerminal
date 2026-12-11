from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import polars as pl
import yfinance as yf

from backend.app.domain.instruments import InstrumentSpec, get_instrument
from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.domain.sessions import OHLCV_COLUMNS, TIMEFRAME_MINUTES, trading_date_of
from backend.app.storage.parquet_store import ParquetMarketStore

YF_INTERVAL_MAP: dict[Timeframe, tuple[str, str]] = {
    Timeframe.M1: ("1m", "7d"),
    Timeframe.M5: ("5m", "60d"),
    Timeframe.M15: ("15m", "60d"),
    Timeframe.H1: ("60m", "730d"),
    Timeframe.D1: ("1d", "max"),
}

# Fail the sync (rather than silently dropping) if more than this share of rows is invalid.
MAX_INVALID_FRACTION = 0.01


def normalize_yfinance_history(
    hist: pd.DataFrame,
    spec: InstrumentSpec,
    timeframe: Timeframe,
    now: datetime | None = None,
) -> tuple[pl.DataFrame, int]:
    """Convert a yfinance history frame to canonical OHLCV.

    * Intraday bars keep their UTC open time.
    * Daily bars are relabelled to their exchange trading date at 00:00 UTC (yfinance
      stamps them at exchange-local midnight, e.g. 18:30 UTC the day before for NSE).
    * The still-forming bar is dropped, as are rows with null or invalid OHLC (never repaired).

    Returns the clean frame and the number of dropped invalid/null rows.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    if isinstance(hist.columns, pd.MultiIndex):
        hist = hist.copy()
        hist.columns = hist.columns.get_level_values(0)
    hist = hist.reset_index()
    ts_col = "Datetime" if "Datetime" in hist.columns else "Date"
    raw_ts = pd.to_datetime(hist[ts_col])

    if timeframe == Timeframe.D1:
        # .dt.date on a tz-aware series yields the exchange-local calendar date.
        ts = pd.to_datetime(raw_ts.dt.date).dt.tz_localize("UTC")
    elif raw_ts.dt.tz is None:
        ts = raw_ts.dt.tz_localize("UTC")
    else:
        ts = raw_ts.dt.tz_convert("UTC")

    df = pl.DataFrame(
        {
            "symbol": [spec.symbol] * len(hist),
            "timeframe": [timeframe.value] * len(hist),
            "timestamp_utc": ts.to_list(),
            "open": hist["Open"].astype(float).tolist(),
            "high": hist["High"].astype(float).tolist(),
            "low": hist["Low"].astype(float).tolist(),
            "close": hist["Close"].astype(float).tolist(),
            "volume": hist["Volume"].fillna(0.0).astype(float).tolist(),
            "source": [f"yfinance:{spec.yfinance_symbol}"] * len(hist),
            "spread": [None] * len(hist),
        },
        strict=False,
    ).with_columns(
        pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("spread").cast(pl.Float64),
        pl.col("open", "high", "low", "close").fill_nan(None),
    )

    # Drop the bar that is still forming (fail-closed: partial bars are never persisted).
    if timeframe == Timeframe.D1:
        today = trading_date_of(now, spec.calendar)
        df = df.filter(pl.col("timestamp_utc").dt.date() < today)
    else:
        bar = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
        df = df.filter(pl.col("timestamp_utc") + bar <= now)

    invalid = (
        pl.any_horizontal(pl.col("open", "high", "low", "close").is_null())
        | (pl.col("open") <= 0)
        | (pl.col("close") <= 0)
        | (pl.col("high") < pl.col("low"))
        | (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("low") > pl.min_horizontal("open", "close"))
        | (pl.col("volume") < 0)
    )
    dropped = int(df.filter(invalid).height)
    if df.height and dropped / df.height > MAX_INVALID_FRACTION:
        raise ValueError(
            f"{spec.symbol} {timeframe.value}: {dropped}/{df.height} rows invalid "
            f"(> {MAX_INVALID_FRACTION:.0%}); refusing to ingest"
        )
    df = (
        df.filter(~invalid)
        .unique(subset=["timestamp_utc"], keep="last")
        .sort("timestamp_utc")
        .select(OHLCV_COLUMNS)
    )
    return df, dropped


def sync_yfinance_symbol(
    symbol: str,
    timeframe: Timeframe,
    store: ParquetMarketStore,
    period: str | None = None,
    now: datetime | None = None,
) -> DataQualitySummary:
    """Fetch OHLCV for a configured V1 symbol via yfinance and upsert it into Parquet.

    Intraday history is merged with what is already stored, so it accumulates beyond
    yfinance's rolling 60/730-day window. A full-history daily fetch (period="max")
    replaces the dataset outright.
    """
    spec = get_instrument(symbol)
    if spec is None or not spec.yfinance_symbol:
        raise ValueError(f"Unsupported or unmapped yfinance symbol: {symbol}")
    if timeframe not in YF_INTERVAL_MAP:
        raise ValueError(f"Unsupported yfinance timeframe: {timeframe}")

    interval, default_period = YF_INTERVAL_MAP[timeframe]
    effective_period = period or default_period
    source = f"yfinance:{spec.yfinance_symbol}"
    # Check provenance before hitting the network (e.g. never overwrite Tickstory XAUUSD).
    store.check_provenance(spec.symbol, timeframe.value, {source})

    hist = yf.Ticker(spec.yfinance_symbol).history(
        period=effective_period,
        interval=interval,
        auto_adjust=False,
    )
    if hist.empty:
        raise ValueError(f"No data returned from yfinance for {spec.yfinance_symbol} ({interval})")

    df, dropped = normalize_yfinance_history(hist, spec, timeframe, now=now)
    incoming_qa = store.validate_ohlcv(df, symbol=spec.symbol, timeframe=timeframe.value)
    if not incoming_qa.passed:
        raise ValueError(
            f"QA check failed for {spec.symbol} {timeframe.value}: {incoming_qa.warnings}"
        )

    full_replace = timeframe == Timeframe.D1 and effective_period == "max"
    merged = df if full_replace else store.merge_with_existing(df, spec.symbol, timeframe.value)
    qa = store.validate_ohlcv(
        merged, symbol=spec.symbol, timeframe=timeframe.value, dropped_rows=dropped
    )
    if not qa.passed:
        raise ValueError(f"QA check failed after merge for {spec.symbol} {timeframe.value}")

    store.write_partitioned(merged, symbol=spec.symbol, timeframe=timeframe.value, qa=qa)
    return qa
