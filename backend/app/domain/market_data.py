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
    spread: float | None = None


class DatasetSummary(BaseModel):
    symbol: str
    timeframe: str
    row_count: int
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    parquet_files: int
    total_size_mb: float
    sources: list[str] = Field(default_factory=list)


class GapRecord(BaseModel):
    """Missing bars inside expected trading hours (start of first missing bar -> next bar)."""

    start_utc: datetime
    end_utc: datetime
    missing_bars: int


class SpikeRecord(BaseModel):
    timestamp_utc: datetime
    log_return: float
    robust_z: float


class DataQualitySummary(BaseModel):
    """QA report. ``passed`` covers structural integrity (blocking); gaps, spikes and
    coverage are reported for downstream consumers to exclude affected windows."""

    symbol: str
    timeframe: str
    total_rows: int
    duplicate_timestamps: int
    non_monotonic_count: int
    invalid_ohlc_count: int
    negative_volume_count: int
    zero_volume_count: int = 0
    dropped_rows: int = 0
    missing_bars: int = 0
    gap_count: int = 0
    coverage_pct: float | None = None
    largest_gaps: list[GapRecord] = Field(default_factory=list)
    spike_count: int = 0
    spikes: list[SpikeRecord] = Field(default_factory=list)
    passed: bool
    warnings: list[str] = Field(default_factory=list)
