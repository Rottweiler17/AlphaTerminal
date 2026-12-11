"""Materialize an M1 series into every timeframe with QA, provenance and manifests."""

from __future__ import annotations

import polars as pl

from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.domain.sessions import ensure_spread_column
from backend.app.storage.parquet_store import ParquetMarketStore, calendar_for

ALL_TIMEFRAMES = [
    Timeframe.M1,
    Timeframe.M5,
    Timeframe.M15,
    Timeframe.H1,
    Timeframe.H4,
    Timeframe.D1,
]


def materialize_m1(
    m1: pl.DataFrame,
    symbol: str,
    store: ParquetMarketStore,
    timeframes: list[Timeframe] | None = None,
    supersedes: set[str] | None = None,
) -> dict[str, DataQualitySummary]:
    """Rebuild (symbol, tf) datasets from a complete M1 series.

    ``supersedes`` lists sources this build explicitly replaces (e.g. a yfinance feed
    being retired); any other foreign source in an existing dataset blocks the write.
    """
    combined = (
        ensure_spread_column(m1).unique(subset=["timestamp_utc"], keep="last").sort("timestamp_utc")
    )
    sources = set(combined["source"].unique().to_list())
    target_tfs = timeframes or ALL_TIMEFRAMES
    calendar = calendar_for(symbol)

    for tf in target_tfs:
        foreign = store.existing_sources(symbol, tf.value) - sources
        if foreign and supersedes and foreign <= supersedes:
            store.delete_dataset(symbol, tf.value)
        store.check_provenance(symbol, tf.value, sources)

    reports: dict[str, DataQualitySummary] = {}
    for tf in target_tfs:
        tf_df = store.resample_ohlcv(combined, tf, calendar)
        qa = store.validate_ohlcv(tf_df, symbol=symbol, timeframe=tf.value)
        if not qa.passed:
            raise ValueError(f"Data QA failed for {symbol} {tf.value}: {qa.warnings}")
        store.write_partitioned(tf_df, symbol=symbol, timeframe=tf.value, qa=qa)
        reports[tf.value] = qa
    return reports
