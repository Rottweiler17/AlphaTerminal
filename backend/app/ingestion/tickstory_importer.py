from __future__ import annotations

from pathlib import Path

import polars as pl

from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.ingestion.materialize import materialize_m1
from backend.app.storage.parquet_store import ParquetMarketStore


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
    return raw.with_columns(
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
    ).select(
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


def load_tickstory_files(csv_paths: list[Path], symbol: str = "XAUUSD") -> pl.DataFrame:
    existing = [p for p in csv_paths if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No Tickstory CSV files found among: {csv_paths}")
    return (
        pl.concat([load_tickstory_csv(p, symbol=symbol) for p in existing], how="vertical")
        .unique(subset=["timestamp_utc"], keep="last")
        .sort("timestamp_utc")
    )


def ingest_tickstory_xauusd(
    csv_paths: list[Path],
    store: ParquetMarketStore,
    symbol: str = "XAUUSD",
    timeframes: list[Timeframe] | None = None,
) -> dict[str, DataQualitySummary]:
    """Build (symbol) datasets from Tickstory M1 CSVs alone (tests / research rebuilds)."""
    return materialize_m1(load_tickstory_files(csv_paths, symbol), symbol, store, timeframes)
