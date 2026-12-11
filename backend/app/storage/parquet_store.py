from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import polars as pl

from backend.app.domain.market_data import DataQualitySummary, Timeframe

TIMEFRAME_POLARS_RULE: dict[Timeframe, str] = {
    Timeframe.M1: "1m",
    Timeframe.M5: "5m",
    Timeframe.M15: "15m",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1d",
}


class ParquetMarketStore:
    """Hive-partitioned Parquet store for multi-symbol, multi-timeframe OHLCV."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def partition_dir(self, symbol: str, timeframe: str) -> Path:
        return self.root / f"symbol={symbol.upper()}" / f"timeframe={timeframe}"

    def validate_ohlcv(self, df: pl.DataFrame, symbol: str, timeframe: str) -> DataQualitySummary:
        total = df.height
        if total == 0:
            return DataQualitySummary(
                symbol=symbol,
                timeframe=timeframe,
                total_rows=0,
                duplicate_timestamps=0,
                non_monotonic_count=0,
                invalid_ohlc_count=0,
                zero_or_neg_volume_count=0,
                passed=False,
                warnings=["Dataset is empty"],
            )

        dup_count = total - df.select("timestamp_utc").n_unique()
        ts_diffs = df.select(pl.col("timestamp_utc").diff().cast(pl.Int64).alias("d"))["d"]
        non_monotonic = int((ts_diffs.drop_nulls() <= 0).sum())
        invalid_ohlc = int(
            df.filter(
                (pl.col("high") < pl.col("low"))
                | (pl.col("high") < pl.col("open"))
                | (pl.col("high") < pl.col("close"))
                | (pl.col("low") > pl.col("open"))
                | (pl.col("low") > pl.col("close"))
                | (pl.col("open") <= 0)
                | (pl.col("close") <= 0)
            ).height
        )
        non_pos_vol = int(df.filter(pl.col("volume") < 0).height)

        warnings: list[str] = []
        if dup_count > 0:
            warnings.append(f"{dup_count} duplicate timestamps detected")
        if non_monotonic > 0:
            warnings.append(f"{non_monotonic} non-monotonic timestamp steps")
        if invalid_ohlc > 0:
            warnings.append(f"{invalid_ohlc} invalid OHLC bars")
        if non_pos_vol > 0:
            warnings.append(f"{non_pos_vol} negative volume rows")

        passed = (
            dup_count == 0
            and non_monotonic == 0
            and invalid_ohlc == 0
            and non_pos_vol == 0
        )
        return DataQualitySummary(
            symbol=symbol,
            timeframe=timeframe,
            total_rows=total,
            duplicate_timestamps=dup_count,
            non_monotonic_count=non_monotonic,
            invalid_ohlc_count=invalid_ohlc,
            zero_or_neg_volume_count=non_pos_vol,
            passed=passed,
            warnings=warnings,
        )

    def write_partitioned(self, df: pl.DataFrame, symbol: str, timeframe: str) -> list[Path]:
        """Atomically write yearly Parquet files for (symbol, timeframe)."""
        if df.is_empty():
            return []

        ordered = df.sort("timestamp_utc").unique(subset=["timestamp_utc"], keep="last")
        ordered = ordered.with_columns(pl.col("timestamp_utc").dt.year().alias("year"))

        target_base = self.partition_dir(symbol, timeframe)
        staging_base = self.root / f".staging_{symbol}_{timeframe}_{uuid.uuid4().hex[:8]}"
        staging_base.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        try:
            for (year,), part in ordered.partition_by("year", as_dict=True).items():
                year_dir = staging_base / f"year={year}"
                year_dir.mkdir(parents=True, exist_ok=True)
                out_file = year_dir / "data.parquet"
                part.drop("year").write_parquet(out_file, compression="zstd")
                written.append(target_base / f"year={year}" / "data.parquet")

            if target_base.exists():
                shutil.rmtree(target_base)
            target_base.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging_base), str(target_base))
            return written
        except Exception:
            if staging_base.exists():
                shutil.rmtree(staging_base, ignore_errors=True)
            raise

    @staticmethod
    def resample_ohlcv(df_1m: pl.DataFrame, timeframe: Timeframe) -> pl.DataFrame:
        if timeframe == Timeframe.M1:
            return df_1m.sort("timestamp_utc")

        rule = TIMEFRAME_POLARS_RULE[timeframe]
        return (
            df_1m.sort("timestamp_utc")
            .group_by_dynamic("timestamp_utc", every=rule, closed="left", label="left")
            .agg(
                [
                    pl.col("symbol").first(),
                    pl.lit(timeframe.value).alias("timeframe"),
                    pl.col("open").first(),
                    pl.col("high").max(),
                    pl.col("low").min(),
                    pl.col("close").last(),
                    pl.col("volume").sum(),
                    pl.col("source").first(),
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
