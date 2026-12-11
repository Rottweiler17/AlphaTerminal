from __future__ import annotations

import pandas as pd
import polars as pl
import yfinance as yf

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.storage.parquet_store import ParquetMarketStore

YF_INTERVAL_MAP: dict[Timeframe, tuple[str, str]] = {
    Timeframe.M1: ("1m", "7d"),
    Timeframe.M5: ("5m", "60d"),
    Timeframe.M15: ("15m", "60d"),
    Timeframe.H1: ("60m", "730d"),
    Timeframe.D1: ("1d", "max"),
}


def sync_yfinance_symbol(
    symbol: str,
    timeframe: Timeframe,
    store: ParquetMarketStore,
    period: str | None = None,
) -> DataQualitySummary:
    """Fetch OHLCV for a configured V1 symbol via yfinance and persist to Parquet."""
    spec = get_instrument(symbol)
    if spec is None or not spec.yfinance_symbol:
        raise ValueError(f"Unsupported or unmapped yfinance symbol: {symbol}")
    if timeframe not in YF_INTERVAL_MAP:
        raise ValueError(f"Unsupported yfinance timeframe: {timeframe}")

    interval, default_period = YF_INTERVAL_MAP[timeframe]
    hist = yf.Ticker(spec.yfinance_symbol).history(
        period=period or default_period,
        interval=interval,
        auto_adjust=False,
    )
    if hist.empty:
        raise ValueError(f"No data returned from yfinance for {spec.yfinance_symbol} ({interval})")

    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)

    hist = hist.reset_index()
    ts_col = "Datetime" if "Datetime" in hist.columns else "Date"
    ts_series = pd.to_datetime(hist[ts_col], utc=True)

    df = pl.DataFrame(
        {
            "symbol": [spec.symbol] * len(hist),
            "timeframe": [timeframe.value] * len(hist),
            "timestamp_utc": ts_series.to_list(),
            "open": hist["Open"].astype(float).tolist(),
            "high": hist["High"].astype(float).tolist(),
            "low": hist["Low"].astype(float).tolist(),
            "close": hist["Close"].astype(float).tolist(),
            "volume": hist["Volume"].fillna(0.0).astype(float).clip(lower=0.0).tolist(),
            "source": [f"yfinance:{spec.yfinance_symbol}"] * len(hist),
        }
    ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))

    df = df.filter(
        (pl.col("open") > 0)
        & (pl.col("high") >= pl.col("low"))
        & (pl.col("close") > 0)
    ).with_columns(
        [
            pl.max_horizontal("high", "open", "close").alias("high"),
            pl.min_horizontal("low", "open", "close").alias("low"),
        ]
    )
    df = (
        df.sort("timestamp_utc")
        .unique(subset=["timestamp_utc"], keep="last")
        .sort("timestamp_utc")
    )

    qa = store.validate_ohlcv(df, symbol=spec.symbol, timeframe=timeframe.value)
    if not qa.passed:
        raise ValueError(f"QA check failed for {spec.symbol} {timeframe.value}: {qa.warnings}")

    store.write_partitioned(df, symbol=spec.symbol, timeframe=timeframe.value)
    return qa
