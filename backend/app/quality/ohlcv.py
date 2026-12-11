"""OHLCV data-quality checks: structural integrity, session-aware gaps and price spikes."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from backend.app.domain.market_data import (
    DataQualitySummary,
    GapRecord,
    SpikeRecord,
    Timeframe,
)
from backend.app.domain.sessions import (
    TIMEFRAME_MINUTES,
    SessionCalendar,
    expected_trading_minutes,
)

TOP_N = 10
SPIKE_WINDOW = 500
SPIKE_MIN_SAMPLES = 50
SPIKE_Z_THRESHOLD = 30.0
SPIKE_MIN_ABS_RETURN = 0.002


def _min_gap_bars(timeframe: Timeframe) -> int:
    # A few missing M1 bars are normal in illiquid minutes (no ticks); report 5+.
    return 5 if timeframe == Timeframe.M1 else 1


def missing_bars_before_each_row(
    ts: pl.Series, timeframe: Timeframe, calendar: SessionCalendar
) -> np.ndarray:
    """Expected-but-absent bars between each row and the previous one."""
    n = ts.len()
    missing = np.zeros(n, dtype=np.int64)
    if n < 2:
        return missing
    interval = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    values = ts.to_list()

    if timeframe == Timeframe.D1:
        has_windows = bool(calendar.windows)
        trading_weekdays = (
            sorted({w.weekday for w in calendar.windows}) if has_windows else list(range(5))
        )
        # Sunday-evening sessions belong to Monday's trading date.
        mask = [d in trading_weekdays and d != 6 for d in range(7)] if has_windows else None
        days = np.array([v.date() for v in values], dtype="datetime64[D]")
        counts = np.busday_count(
            days[:-1] + np.timedelta64(1, "D"), days[1:], weekmask=mask or "1111100"
        )
        missing[1:] = np.maximum(counts, 0)
        return missing

    diffs = np.diff(np.array([v.timestamp() for v in values])) / 60.0
    step = interval.total_seconds() / 60.0
    for i in np.nonzero(diffs > step)[0]:
        start = values[i] + interval
        end = values[i + 1]
        missing[i + 1] = expected_trading_minutes(start, end, calendar) // int(step)
    return missing


def _detect_spikes(df: pl.DataFrame, after_closure: np.ndarray) -> tuple[int, list[SpikeRecord]]:
    scored = (
        df.select(
            "timestamp_utc",
            pl.col("close").log().diff().alias("r"),
        )
        .with_columns(
            pl.col("r")
            .abs()
            .rolling_median(window_size=SPIKE_WINDOW, min_samples=SPIKE_MIN_SAMPLES)
            .shift(1)  # scale from strictly past returns
            .alias("scale")
        )
        .with_columns(
            (pl.col("r").abs() / (1.4826 * pl.col("scale"))).alias("z"),
            pl.Series("after_closure", after_closure),
        )
        .filter(
            (pl.col("z") > SPIKE_Z_THRESHOLD)
            & (pl.col("r").abs() > SPIKE_MIN_ABS_RETURN)
            & ~pl.col("after_closure")
            & pl.col("z").is_finite()
        )
        .sort("z", descending=True)
    )
    records = [
        SpikeRecord(timestamp_utc=row[0], log_return=round(row[1], 6), robust_z=round(row[2], 1))
        for row in scored.select("timestamp_utc", "r", "z").head(TOP_N).iter_rows()
    ]
    return scored.height, records


def validate_ohlcv(
    df: pl.DataFrame,
    symbol: str,
    timeframe: str,
    calendar: SessionCalendar | None = None,
    dropped_rows: int = 0,
) -> DataQualitySummary:
    total = df.height
    if total == 0:
        return DataQualitySummary(
            symbol=symbol,
            timeframe=timeframe,
            total_rows=0,
            duplicate_timestamps=0,
            non_monotonic_count=0,
            invalid_ohlc_count=0,
            negative_volume_count=0,
            dropped_rows=dropped_rows,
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
            | pl.any_horizontal(pl.col("open", "high", "low", "close").is_null())
            | pl.any_horizontal(pl.col("open", "high", "low", "close").is_nan())
        ).height
    )
    neg_vol = int(df.filter(pl.col("volume") < 0).height)
    zero_vol = int(df.filter(pl.col("volume") == 0).height)

    structural_ok = dup_count == 0 and non_monotonic == 0 and invalid_ohlc == 0 and neg_vol == 0

    warnings: list[str] = []
    if dup_count > 0:
        warnings.append(f"{dup_count} duplicate timestamps detected")
    if non_monotonic > 0:
        warnings.append(f"{non_monotonic} non-monotonic timestamp steps")
    if invalid_ohlc > 0:
        warnings.append(f"{invalid_ohlc} invalid OHLC bars")
    if neg_vol > 0:
        warnings.append(f"{neg_vol} negative volume rows")
    if dropped_rows > 0:
        warnings.append(f"{dropped_rows} source rows dropped (null/invalid/forming bar)")
    if zero_vol == total:
        warnings.append("Volume is zero for every bar (index/quote series: no volume data)")

    summary = DataQualitySummary(
        symbol=symbol,
        timeframe=timeframe,
        total_rows=total,
        duplicate_timestamps=dup_count,
        non_monotonic_count=non_monotonic,
        invalid_ohlc_count=invalid_ohlc,
        negative_volume_count=neg_vol,
        zero_volume_count=zero_vol,
        dropped_rows=dropped_rows,
        passed=structural_ok,
        warnings=warnings,
    )
    if not structural_ok:
        # Gap/spike analysis assumes sorted unique timestamps; skip until structure is fixed.
        return summary

    tf = Timeframe(timeframe)
    cal = calendar or SessionCalendar()
    ts = df["timestamp_utc"]
    missing = missing_bars_before_each_row(ts, tf, cal)
    min_bars = _min_gap_bars(tf)
    gap_idx = np.nonzero(missing >= min_bars)[0]
    interval = timedelta(minutes=TIMEFRAME_MINUTES[tf])
    ts_values = ts.to_list()
    gaps = sorted(
        (
            GapRecord(
                start_utc=ts_values[i - 1]
                + (interval if tf != Timeframe.D1 else timedelta(days=1)),
                end_utc=ts_values[i],
                missing_bars=int(missing[i]),
            )
            for i in gap_idx
        ),
        key=lambda g: g.missing_bars,
        reverse=True,
    )
    missing_total = int(missing.sum())

    if tf == Timeframe.D1:
        after_closure = missing > 0
    else:
        step_ns = int(interval.total_seconds() * 1e9)
        after_closure = (ts_diffs.fill_null(step_ns) > step_ns).to_numpy()
    spike_count, spikes = _detect_spikes(df, after_closure)

    summary.missing_bars = missing_total
    summary.gap_count = len(gaps)
    summary.coverage_pct = round(100.0 * total / (total + missing_total), 3)
    summary.largest_gaps = gaps[:TOP_N]
    summary.spike_count = spike_count
    summary.spikes = spikes
    if gaps:
        summary.warnings.append(
            f"{len(gaps)} gaps / {missing_total} missing bars in expected trading hours "
            f"(coverage {summary.coverage_pct}%; holidays not yet modelled)"
        )
    if spike_count:
        summary.warnings.append(f"{spike_count} price spikes (robust z > {SPIKE_Z_THRESHOLD:g})")
    return summary
