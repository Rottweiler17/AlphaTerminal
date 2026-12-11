from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import polars as pl

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import DataQualitySummary, Timeframe
from backend.app.domain.sessions import (
    OHLCV_COLUMNS,
    SessionCalendar,
    ensure_spread_column,
    resample_ohlcv,
)
from backend.app.quality.ohlcv import validate_ohlcv

logger = logging.getLogger(__name__)

QA_MANIFEST = "_qa.json"


class ProvenanceError(ValueError):
    """Raised when a write would mix data from different sources in one dataset."""


def calendar_for(symbol: str) -> SessionCalendar | None:
    spec = get_instrument(symbol)
    return spec.calendar if spec else None


class ParquetMarketStore:
    """Hive-partitioned Parquet store for multi-symbol, multi-timeframe OHLCV."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def partition_dir(self, symbol: str, timeframe: str) -> Path:
        return self.root / f"symbol={symbol.upper()}" / f"timeframe={timeframe}"

    def _files(self, symbol: str, timeframe: str) -> list[Path]:
        base = self.partition_dir(symbol, timeframe)
        return sorted(base.rglob("*.parquet")) if base.exists() else []

    def read_partition(self, symbol: str, timeframe: str) -> pl.DataFrame | None:
        files = self._files(symbol, timeframe)
        if not files:
            return None
        return (
            ensure_spread_column(pl.read_parquet([str(f) for f in files], hive_partitioning=False))
            .select(OHLCV_COLUMNS)
            .sort("timestamp_utc")
        )

    def existing_sources(self, symbol: str, timeframe: str) -> set[str]:
        files = self._files(symbol, timeframe)
        if not files:
            return set()
        return set(
            pl.scan_parquet([str(f) for f in files], hive_partitioning=False)
            .select(pl.col("source").unique())
            .collect()["source"]
            .to_list()
        )

    def check_provenance(self, symbol: str, timeframe: str, incoming: set[str]) -> None:
        foreign = self.existing_sources(symbol, timeframe) - incoming
        if foreign:
            raise ProvenanceError(
                f"{symbol.upper()}/{timeframe} holds data from {sorted(foreign)}; refusing to "
                f"mix with {sorted(incoming)}. Remove the dataset explicitly to switch source."
            )

    def merge_with_existing(self, df: pl.DataFrame, symbol: str, timeframe: str) -> pl.DataFrame:
        """Upsert ``df`` into the stored history (incoming rows win on timestamp overlap)."""
        incoming = ensure_spread_column(df).select(OHLCV_COLUMNS)
        self.check_provenance(symbol, timeframe, set(incoming["source"].unique().to_list()))
        existing = self.read_partition(symbol, timeframe)
        if existing is None:
            return incoming.sort("timestamp_utc")

        overlap = existing.join(incoming, on="timestamp_utc", how="inner", suffix="_new")
        if overlap.height:
            changed = overlap.filter(
                (pl.col("close") - pl.col("close_new")).abs() > 1e-9 * pl.col("close").abs()
            ).height
            if changed:
                logger.warning(
                    "%s/%s: %d of %d overlapping bars revised by source",
                    symbol,
                    timeframe,
                    changed,
                    overlap.height,
                )
        return (
            pl.concat([existing, incoming], how="vertical_relaxed")
            .unique(subset=["timestamp_utc"], keep="last")
            .sort("timestamp_utc")
        )

    def validate_ohlcv(
        self, df: pl.DataFrame, symbol: str, timeframe: str, dropped_rows: int = 0
    ) -> DataQualitySummary:
        return validate_ohlcv(
            df, symbol, timeframe, calendar=calendar_for(symbol), dropped_rows=dropped_rows
        )

    def write_partitioned(
        self,
        df: pl.DataFrame,
        symbol: str,
        timeframe: str,
        qa: DataQualitySummary | None = None,
    ) -> list[Path]:
        """Replace (symbol, timeframe) with yearly Parquet files via a staged directory swap."""
        if df.is_empty():
            return []

        ordered = (
            ensure_spread_column(df)
            .select(OHLCV_COLUMNS)
            .unique(subset=["timestamp_utc"], keep="last")
            .sort("timestamp_utc")
            .with_columns(pl.col("timestamp_utc").dt.year().alias("year"))
        )

        target_base = self.partition_dir(symbol, timeframe)
        token = uuid.uuid4().hex[:8]
        staging_base = self.root / f".staging_{symbol}_{timeframe}_{token}"
        backup_base = self.root / f".backup_{symbol}_{timeframe}_{token}"
        staging_base.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        try:
            for (year,), part in ordered.partition_by("year", as_dict=True).items():
                year_dir = staging_base / f"year={year}"
                year_dir.mkdir(parents=True, exist_ok=True)
                part.drop("year").write_parquet(year_dir / "data.parquet", compression="zstd")
                written.append(target_base / f"year={year}" / "data.parquet")
            if qa is not None:
                (staging_base / QA_MANIFEST).write_text(qa.model_dump_json(indent=2), "utf-8")
        except Exception:
            shutil.rmtree(staging_base, ignore_errors=True)
            raise

        target_base.parent.mkdir(parents=True, exist_ok=True)
        had_previous = target_base.exists()
        if had_previous:
            target_base.rename(backup_base)
        try:
            staging_base.rename(target_base)
        except Exception:
            if had_previous:
                backup_base.rename(target_base)
            shutil.rmtree(staging_base, ignore_errors=True)
            raise
        if had_previous:
            shutil.rmtree(backup_base, ignore_errors=True)
        return written

    def delete_dataset(self, symbol: str, timeframe: str) -> bool:
        """Explicitly remove a dataset (e.g. to switch its source). Returns True if removed."""
        target = self.partition_dir(symbol, timeframe)
        if not target.exists():
            return False
        logger.warning(
            "Deleting dataset %s/%s (sources=%s)",
            symbol,
            timeframe,
            sorted(self.existing_sources(symbol, timeframe)),
        )
        shutil.rmtree(target)
        return True

    def read_qa_manifest(self, symbol: str, timeframe: str) -> DataQualitySummary | None:
        path = self.partition_dir(symbol, timeframe) / QA_MANIFEST
        if not path.exists():
            return None
        return DataQualitySummary.model_validate_json(path.read_text("utf-8"))

    @staticmethod
    def resample_ohlcv(
        df_1m: pl.DataFrame,
        timeframe: Timeframe,
        calendar: SessionCalendar | None = None,
    ) -> pl.DataFrame:
        return resample_ohlcv(df_1m, timeframe, calendar)
