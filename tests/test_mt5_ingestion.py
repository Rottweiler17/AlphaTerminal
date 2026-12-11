"""MT5 CSV import, backfill splicing, session eras, lot-size history, source supersession."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from backend.app.domain.instruments import get_instrument
from backend.app.domain.sessions import expected_trading_minutes
from backend.app.ingestion.materialize import materialize_m1
from backend.app.ingestion.mt5_csv_importer import (
    SpliceError,
    load_mt5_csv,
    splice_with_backfill,
)
from backend.app.storage.parquet_store import ParquetMarketStore, ProvenanceError

HEADER = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"


def _write_mt5(path: Path, start_m1: datetime, n_m1: int, spread: int = 20) -> Path:
    lines = [HEADER]
    # Two leading coarse (H1) bars, as MT5 pads early history.
    for h in (2, 1):
        t = start_m1 - timedelta(hours=h)
        lines.append(
            f"{t:%Y.%m.%d}\t{t:%H:%M:%S}\t2000.000\t2001.000\t1999.000\t2000.500\t50\t0\t0\n"
        )
    for i in range(n_m1):
        t = start_m1 + timedelta(minutes=i)
        sp = spread if i % 2 == 0 else 0  # 0 = spread not recorded
        lines.append(
            f"{t:%Y.%m.%d}\t{t:%H:%M:%S}\t2000.123\t2000.623\t1999.623\t2000.223\t10\t0\t{sp}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_load_mt5_csv_detects_m1_start_converts_spread_and_drops_last_bar(tmp_path: Path) -> None:
    start = datetime(2024, 1, 8, 5, 0, tzinfo=UTC)
    csv = _write_mt5(tmp_path / "XAUUSD_M1_2020-present.csv", start, 600)
    df = load_mt5_csv(csv, "XAUUSD", now=datetime(2025, 1, 1, tzinfo=UTC))

    assert df["timestamp_utc"][0] == start  # coarse H1 padding skipped
    assert df.height == 599  # final (possibly forming) bar dropped
    assert df["source"][0] == "mt5_csv:XAUUSD"
    assert df["spread"][0] == pytest.approx(0.020)  # 20 points x 0.001 (3-digit prices)
    assert df["spread"][1] is None  # 0 means not recorded
    assert df["volume"][0] == 10.0  # tick volume


def _m1(start: datetime, closes: list[float], source: str) -> pl.DataFrame:
    n = len(closes)
    return pl.DataFrame(
        {
            "symbol": ["XAUUSD"] * n,
            "timeframe": ["1m"] * n,
            "timestamp_utc": [start + timedelta(minutes=i) for i in range(n)],
            "open": closes,
            "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes],
            "close": closes,
            "volume": [1.0] * n,
            "source": [source] * n,
            "spread": [None] * n,
        }
    ).with_columns(
        pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")), pl.col("spread").cast(pl.Float64)
    )


def test_splice_prepends_backfill_only_before_primary_and_checks_agreement() -> None:
    t0 = datetime(2024, 1, 8, 0, 0, tzinfo=UTC)
    backfill = _m1(t0, [2000.0] * 3000, "tickstory_csv")
    primary = _m1(t0 + timedelta(minutes=1000), [2000.1] * 3000, "mt5_csv:XAUUSD")

    spliced, stats = splice_with_backfill(primary, backfill)
    assert stats["overlap_bars"] == 2000
    assert spliced.height == 4000
    assert spliced.filter(pl.col("source") == "tickstory_csv")["timestamp_utc"].max() < (
        t0 + timedelta(minutes=1000)
    )

    bad_primary = _m1(t0 + timedelta(minutes=1000), [2010.0] * 3000, "mt5_csv:XAUUSD")
    with pytest.raises(SpliceError):
        splice_with_backfill(bad_primary, backfill)


def test_ustec_session_eras() -> None:
    cal = get_instrument("NAS100").calendar
    # 2022 (16:00 close era): Tuesday 16:00-18:30 NY is closed.
    assert (
        expected_trading_minutes(
            datetime(2022, 3, 15, 20, 0, tzinfo=UTC), datetime(2022, 3, 15, 22, 30, tzinfo=UTC), cal
        )
        == 0
    )
    # 2024 (current era): 16:00-17:00 NY is open, 17:00-18:00 closed.
    assert (
        expected_trading_minutes(
            datetime(2024, 3, 12, 20, 0, tzinfo=UTC), datetime(2024, 3, 12, 22, 0, tzinfo=UTC), cal
        )
        == 60
    )


def test_lot_size_history_is_fail_closed() -> None:
    nifty = get_instrument("NIFTY")
    assert nifty.lot_size == 65
    assert nifty.lot_size_on(date(2025, 6, 2)) == 75
    assert nifty.lot_size_on(date(2026, 2, 2)) == 65
    with pytest.raises(ValueError):
        nifty.lot_size_on(date(2023, 1, 2))


def test_materialize_supersedes_only_declared_sources(tmp_path: Path) -> None:
    store = ParquetMarketStore(tmp_path / "pq")
    t0 = datetime(2024, 1, 8, 0, 0, tzinfo=UTC)
    old = _m1(t0, [1.0] * 10, "yfinance:NQ=F").with_columns(pl.lit("NAS100").alias("symbol"))
    store.write_partitioned(old, "NAS100", "1m")
    new = _m1(t0, [2.0] * 10, "mt5_csv:USTEC").with_columns(pl.lit("NAS100").alias("symbol"))

    from backend.app.domain.market_data import Timeframe

    with pytest.raises(ProvenanceError):
        materialize_m1(new, "NAS100", store, timeframes=[Timeframe.M1])
    materialize_m1(new, "NAS100", store, [Timeframe.M1], supersedes={"yfinance:NQ=F"})
    assert store.existing_sources("NAS100", "1m") == {"mt5_csv:USTEC"}
