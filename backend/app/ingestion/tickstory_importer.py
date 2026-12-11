from __future__ import annotations

from pathlib import Path

import polars as pl

from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.storage.parquet_store import ParquetMarketStore, calendar_for


def load_tickstory_csv(csv_path: Path, symbol: str = "XAUUSD") -> pl.DataFrame:
    """Load a Tickstory M1 CSV (`Date,Timestamp,Open,High,Low,Close,Volume`) into canonical UTC."""
    raw = pl.read_csv(
        csv_path,
        schema_overrides={
            "Date": pl.Utf8,
            "Timestamp": pl.Utf8,
            "Open": pl.Float64,
            "High": pl.Float64,
            "Low": pl.Float64,
            "Close": pl.Float64,
            "Volume": pl.Float64,
        },
    )
    return (
        raw.with_columns(
            [
                pl.lit(symbol.upper()).alias("symbol"),
                pl.lit(Timeframe.M1.value).alias("timeframe"),
                (pl.col("Date") + " " + pl.col("Timestamp"))
                .str.strptime(pl.Datetime("us"), format="%Y%m%d %H:%M:%S")
                .dt.replace_time_zone("UTC")
                .alias("timestamp_utc"),
                pl.col("Open").alias("open"),
                pl.col("High").alias("high"),
                pl.col("Low").alias("low"),
                pl.col("Close").alias("close"),
                pl.col("Volume").alias("volume"),
                pl.lit("tickstory_csv").alias("source"),
            ]
        )
        .select(
            [
                "symbol",
                "timeframe",
                "timestamp_utc",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "source",
            ]
        )
    )


def ingest_tickstory_xauusd(
    csv_paths: list[Path],
    store: ParquetMarketStore,
    symbol: str = "XAUUSD",
    timeframes: list[Timeframe] | None = None,
) -> dict[str, DataQualitySummary]:
    """Combine Tickstory M1 CSVs, run QA, and materialize M1..D1 Parquet partitions."""
    existing = [p for p in csv_paths if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No Tickstory CSV files found among: {csv_paths}")

    frames = [load_tickstory_csv(p, symbol=symbol) for p in existing]
    combined = (
        pl.concat(frames, how="vertical")
        .sort("timestamp_utc")
        .unique(subset=["timestamp_utc"], keep="last")
        .sort("timestamp_utc")
    )

    target_tfs = timeframes or [
        Timeframe.M1,
        Timeframe.M5,
        Timeframe.M15,
        Timeframe.H1,
        Timeframe.H4,
        Timeframe.D1,
    ]
    reports: dict[str, DataQualitySummary] = {}
    calendar = calendar_for(symbol)

    # Full rebuild: only allowed over data that came from Tickstory itself.
    for tf in target_tfs:
        store.check_provenance(symbol, tf.value, {"tickstory_csv"})

    for tf in target_tfs:
        tf_df = combined if tf == Timeframe.M1 else store.resample_ohlcv(combined, tf, calendar)
        qa = store.validate_ohlcv(tf_df, symbol=symbol, timeframe=tf.value)
        if not qa.passed:
            raise ValueError(f"Data QA failed for {symbol} {tf.value}: {qa.warnings}")
        store.write_partitioned(tf_df, symbol=symbol, timeframe=tf.value, qa=qa)
        reports[tf.value] = qa

    return reports
