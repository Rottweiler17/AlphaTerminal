"""Regression tests for the Phase 0 data-layer review fixes."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import (
    expected_trading_minutes,
    resample_ohlcv,
    trading_date_of,
)
from backend.app.ingestion.yfinance_loader import normalize_yfinance_history
from backend.app.main import app
from backend.app.quality.ohlcv import validate_ohlcv
from backend.app.storage.parquet_store import ParquetMarketStore, ProvenanceError

XAU = get_instrument("XAUUSD")
NIFTY = get_instrument("NIFTY")


def _bars(
    timestamps: list[datetime],
    symbol: str = "XAUUSD",
    tf: str = "1m",
    source: str = "tickstory_csv",
    closes: list[float] | None = None,
) -> pl.DataFrame:
    closes = closes or [2000.0 + i * 0.01 for i in range(len(timestamps))]
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(timestamps),
            "timeframe": [tf] * len(timestamps),
            "timestamp_utc": timestamps,
            "open": closes,
            "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes],
            "close": closes,
            "volume": [1.0] * len(timestamps),
            "source": [source] * len(timestamps),
        }
    ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))


def _minutes(start: datetime, end: datetime) -> list[datetime]:
    out, t = [], start
    while t < end:
        out.append(t)
        t += timedelta(minutes=1)
    return out


# ---------- 1. Session-aware D1 / H4 buckets (no Sunday stub candles) ----------


def test_gold_d1_has_no_sunday_bar_and_uses_17ny_day_end() -> None:
    # Winter week: Sunday 2024-01-07 23:00 UTC (18:00 NY) open .. Monday 21:59 UTC (16:59 NY).
    sunday_open = datetime(2024, 1, 7, 23, 0, tzinfo=UTC)
    monday_close = datetime(2024, 1, 8, 22, 0, tzinfo=UTC)
    # Summer Friday: last bar 20:59 UTC (16:59 EDT) must stay on Friday.
    friday = _minutes(
        datetime(2024, 7, 12, 20, 0, tzinfo=UTC), datetime(2024, 7, 12, 21, 0, tzinfo=UTC)
    )
    df = _bars(_minutes(sunday_open, monday_close) + friday)

    d1 = resample_ohlcv(df, Timeframe.D1, XAU.calendar)
    labels = d1["timestamp_utc"].to_list()
    assert labels == [
        datetime(2024, 1, 8, tzinfo=UTC),  # Sunday evening folded into Monday
        datetime(2024, 7, 12, tzinfo=UTC),
    ]
    assert all(ts.weekday() != 6 for ts in labels)
    assert d1["open"][0] == df["open"][0]


def test_gold_h4_grid_is_anchored_to_17ny() -> None:
    df = _bars(
        _minutes(datetime(2024, 1, 8, 0, 0, tzinfo=UTC), datetime(2024, 1, 8, 12, 0, tzinfo=UTC))
    )
    h4 = resample_ohlcv(df, Timeframe.H4, XAU.calendar)
    # EST = UTC-5, so 17/21/01/05 NY -> 22/02/06/10 UTC.
    hours = [ts.hour for ts in h4["timestamp_utc"].to_list()]
    # Data ends 12:00 UTC, mid-way through the 10:00 bar, so that bar is dropped.
    assert hours == [22, 2, 6]


def test_nse_h1_bars_anchor_at_0915_ist() -> None:
    # 09:15 IST = 03:45 UTC
    df = _bars(
        _minutes(datetime(2024, 1, 8, 3, 45, tzinfo=UTC), datetime(2024, 1, 8, 6, 45, tzinfo=UTC)),
        symbol="NIFTY",
    )
    h1 = resample_ohlcv(df, Timeframe.H1, NIFTY.calendar)
    assert [ts.strftime("%H:%M") for ts in h1["timestamp_utc"].to_list()] == [
        "03:45",
        "04:45",
        "05:45",
    ]


def test_trading_date_of_respects_day_end() -> None:
    # 17:30 NY Friday belongs to next trading date (Saturday label never has bars).
    assert trading_date_of(datetime(2024, 1, 8, 22, 30, tzinfo=UTC), XAU.calendar) == date(
        2024, 1, 9
    )
    assert trading_date_of(datetime(2024, 1, 8, 21, 59, tzinfo=UTC), XAU.calendar) == date(
        2024, 1, 8
    )
    # NSE: 15:00 IST stays on the same date.
    assert trading_date_of(datetime(2024, 1, 8, 9, 30, tzinfo=UTC), NIFTY.calendar) == date(
        2024, 1, 8
    )


def test_incomplete_last_bar_dropped_but_session_close_bar_kept() -> None:
    # Gold data ending 19:00 NY (one hour into the next trading day): that D1 bar is partial.
    ts = _minutes(datetime(2024, 1, 8, 23, 0, tzinfo=UTC), datetime(2024, 1, 10, 0, 0, tzinfo=UTC))
    d1 = resample_ohlcv(_bars(ts), Timeframe.D1, XAU.calendar)
    assert d1["timestamp_utc"].to_list() == [datetime(2024, 1, 9, tzinfo=UTC)]

    # NSE data ending at the 15:30 close: the 15:15 H1 bar (15:15-16:15) is complete.
    nse = _minutes(datetime(2024, 1, 8, 3, 45, tzinfo=UTC), datetime(2024, 1, 8, 10, 0, tzinfo=UTC))
    h1 = resample_ohlcv(_bars(nse, symbol="NIFTY"), Timeframe.H1, NIFTY.calendar)
    assert h1["timestamp_utc"][-1] == datetime(2024, 1, 8, 9, 45, tzinfo=UTC)
    assert h1.height == 7


# ---------- 2. Gap and spike detection ----------


def test_daily_break_and_weekend_are_not_gaps_but_holes_are() -> None:
    assert (
        expected_trading_minutes(
            datetime(2024, 1, 8, 22, 0, tzinfo=UTC),
            datetime(2024, 1, 8, 23, 0, tzinfo=UTC),
            XAU.calendar,
        )
        == 0
    )  # 17:00-18:00 NY daily break
    assert (
        expected_trading_minutes(
            datetime(2024, 1, 5, 22, 0, tzinfo=UTC),
            datetime(2024, 1, 7, 23, 0, tzinfo=UTC),
            XAU.calendar,
        )
        == 0
    )  # Friday close -> Sunday open

    # Monday session with the daily break, and a 30-minute hole at 10:00 UTC.
    ts = _minutes(datetime(2024, 1, 8, 0, 0, tzinfo=UTC), datetime(2024, 1, 8, 22, 0, tzinfo=UTC))
    ts += _minutes(datetime(2024, 1, 8, 23, 0, tzinfo=UTC), datetime(2024, 1, 9, 1, 0, tzinfo=UTC))
    hole_start = datetime(2024, 1, 8, 10, 0, tzinfo=UTC)
    ts = [t for t in ts if not hole_start <= t < hole_start + timedelta(minutes=30)]

    qa = validate_ohlcv(_bars(ts), "XAUUSD", "1m", XAU.calendar)
    assert qa.passed is True
    assert qa.gap_count == 1
    assert qa.missing_bars == 30
    assert qa.largest_gaps[0].start_utc == hole_start
    assert qa.coverage_pct is not None and qa.coverage_pct < 100


def test_d1_gap_counts_missing_weekdays_only() -> None:
    days = [datetime(2024, 1, d, tzinfo=UTC) for d in (8, 9, 10, 12, 15)]  # Thu 11th missing
    qa = validate_ohlcv(_bars(days, tf="1d"), "XAUUSD", "1d", XAU.calendar)
    assert qa.missing_bars == 1
    assert qa.gap_count == 1


def test_spike_detected_but_session_open_jump_ignored() -> None:
    ts = _minutes(datetime(2024, 1, 8, 0, 0, tzinfo=UTC), datetime(2024, 1, 8, 12, 0, tzinfo=UTC))
    closes = [2000.0 + (0.05 if i % 2 else -0.05) for i in range(len(ts))]
    closes[400] = 2100.0  # 5% one-minute spike, reverts next bar
    qa = validate_ohlcv(_bars(ts, closes=closes), "XAUUSD", "1m", XAU.calendar)
    assert qa.spike_count >= 1
    assert qa.spikes[0].timestamp_utc == ts[400]


# ---------- 3. Merge on sync + provenance guard + safe swap ----------


def test_merge_keeps_history_and_new_rows_win(tmp_path: Path) -> None:
    store = ParquetMarketStore(tmp_path / "pq")
    t0 = datetime(2024, 1, 8, 4, 0, tzinfo=UTC)
    old = _bars(
        [t0 + timedelta(minutes=15 * i) for i in range(4)],
        symbol="NAS100",
        tf="15m",
        source="yfinance:NQ=F",
        closes=[1.0, 2.0, 3.0, 4.0],
    )
    store.write_partitioned(old, "NAS100", "15m")

    new = _bars(
        [t0 + timedelta(minutes=15 * i) for i in range(3, 6)],
        symbol="NAS100",
        tf="15m",
        source="yfinance:NQ=F",
        closes=[40.0, 5.0, 6.0],
    )
    merged = store.merge_with_existing(new, "NAS100", "15m")
    assert merged.height == 6
    assert merged["close"].to_list() == [1.0, 2.0, 3.0, 40.0, 5.0, 6.0]

    store.write_partitioned(merged, "NAS100", "15m")
    assert store.read_partition("NAS100", "15m").height == 6
    leftovers = [p.name for p in (tmp_path / "pq").iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_provenance_guard_blocks_mixing_sources(tmp_path: Path) -> None:
    store = ParquetMarketStore(tmp_path / "pq")
    store.write_partitioned(_bars([datetime(2024, 1, 8, tzinfo=UTC)], tf="1d"), "XAUUSD", "1d")
    with pytest.raises(ProvenanceError):
        store.merge_with_existing(
            _bars([datetime(2024, 1, 9, tzinfo=UTC)], tf="1d", source="yfinance:GC=F"),
            "XAUUSD",
            "1d",
        )


def test_qa_manifest_roundtrip(tmp_path: Path) -> None:
    store = ParquetMarketStore(tmp_path / "pq")
    df = _bars([datetime(2024, 1, 8, tzinfo=UTC), datetime(2024, 1, 9, tzinfo=UTC)], tf="1d")
    qa = store.validate_ohlcv(df, "XAUUSD", "1d")
    store.write_partitioned(df, "XAUUSD", "1d", qa=qa)
    assert store.read_qa_manifest("XAUUSD", "1d") == qa


# ---------- 4 & 5. yfinance normalisation ----------


def _yf_frame(
    index: pd.DatetimeIndex, rows: list[tuple[float, float, float, float]]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [r[0] for r in rows],
            "High": [r[1] for r in rows],
            "Low": [r[2] for r in rows],
            "Close": [r[3] for r in rows],
            "Volume": [0] * len(rows),
        },
        index=index.rename("Date"),
    )


def test_yfinance_daily_relabelled_to_trading_date_and_forming_bar_dropped() -> None:
    idx = pd.DatetimeIndex(["2024-01-08", "2024-01-09", "2024-01-10"]).tz_localize("Asia/Kolkata")
    hist = _yf_frame(idx, [(100, 101, 99, 100.5)] * 3)
    # 2024-01-10 11:00 IST: the 10th is still trading.
    now = datetime(2024, 1, 10, 5, 30, tzinfo=UTC)
    df, dropped = normalize_yfinance_history(hist, NIFTY, Timeframe.D1, now=now)
    assert df["timestamp_utc"].to_list() == [
        datetime(2024, 1, 8, tzinfo=UTC),
        datetime(2024, 1, 9, tzinfo=UTC),
    ]
    assert dropped == 0


def test_yfinance_intraday_forming_bar_dropped_and_invalid_rejected_not_repaired() -> None:
    idx = pd.DatetimeIndex(
        [f"2024-01-08 09:{m:02d}" for m in (15, 30, 45)] + ["2024-01-08 10:00"]
    ).tz_localize("Asia/Kolkata")
    rows = [(100, 101, 99, 100.5)] * 4
    rows[1] = (100, 100.2, 99, 100.9)  # close above high: must be rejected
    hist = _yf_frame(idx, rows)
    hist.index = hist.index.rename("Datetime")
    now = datetime(2024, 1, 8, 4, 40, tzinfo=UTC)  # 10:10 IST: 10:00 bar still forming
    with pytest.raises(ValueError, match="invalid"):
        normalize_yfinance_history(hist, NIFTY, Timeframe.M15, now=now)  # 1/3 > 1% threshold

    rows[1] = (100, 101, 99, 100.5)
    hist = _yf_frame(idx, rows)
    hist.index = hist.index.rename("Datetime")
    df, dropped = normalize_yfinance_history(hist, NIFTY, Timeframe.M15, now=now)
    assert df.height == 3
    assert df["timestamp_utc"][-1] == datetime(2024, 1, 8, 4, 15, tzinfo=UTC)  # 09:45 IST


# ---------- API: CORS + symbol validation ----------


def test_api_rejects_unknown_symbol_and_allows_frontend_origin() -> None:
    client = TestClient(app)
    res = client.get("/api/v1/market-data/ohlcv", params={"symbol": "../../etc", "timeframe": "1d"})
    assert res.status_code == 404

    res = client.get("/api/v1/health", headers={"Origin": "http://localhost:3010"})
    assert res.headers.get("access-control-allow-origin") == "http://localhost:3010"


def test_features_endpoint_column_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.core.config import settings
    from backend.app.features.pipeline import FeatureStore

    df = _bars(
        [datetime(2024, 1, 8, tzinfo=UTC) + timedelta(minutes=15 * i) for i in range(5)], tf="15m"
    ).with_columns(vwap=pl.lit(1.0), data_ok=pl.lit(True))
    FeatureStore(tmp_path).write(df, "XAUUSD", "15m")
    monkeypatch.setattr(settings, "features_root", tmp_path)
    client = TestClient(app)
    res = client.get("/api/v1/features/XAUUSD/15m", params={"limit": 2, "columns": "vwap,vwap"})
    assert res.status_code == 200
    assert res.json() == [
        {"timestamp_utc": "2024-01-08T00:45:00+00:00", "vwap": 1.0},
        {"timestamp_utc": "2024-01-08T01:00:00+00:00", "vwap": 1.0},
    ]
    assert client.get("/api/v1/features/XAUUSD/15m", params={"columns": "nope"}).status_code == 422
