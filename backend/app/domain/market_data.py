from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Timeframe(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class OHLCVBar(BaseModel):
    symbol: str
    timeframe: Timeframe
    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str


class DatasetSummary(BaseModel):
    symbol: str
    timeframe: str
    row_count: int
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    parquet_files: int
    total_size_mb: float
    sources: list[str] = Field(default_factory=list)


class DataQualitySummary(BaseModel):
    symbol: str
    timeframe: str
    total_rows: int
    duplicate_timestamps: int
    non_monotonic_count: int
    invalid_ohlc_count: int
    zero_or_neg_volume_count: int
    passed: bool
    warnings: list[str] = Field(default_factory=list)
