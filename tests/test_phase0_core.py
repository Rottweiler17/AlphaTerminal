from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.app.domain.instruments import get_instrument, list_instruments
from backend.app.domain.market_data import Timeframe
from backend.app.ingestion.tickstory_importer import ingest_tickstory_xauusd
from backend.app.main import app
from backend.app.storage.duckdb_engine import DuckDBMarketEngine
from backend.app.storage.parquet_store import ParquetMarketStore


def test_v1_instruments_registry() -> None:
    instruments = list_instruments()
    symbols = {inst.symbol for inst in instruments}
    assert {"XAUUSD", "NAS100", "NIFTY", "BANKNIFTY", "FINNIFTY", "DXY", "VIX"} <= symbols
    assert get_instrument("NIFTY") is not None
    assert get_instrument("NIFTY").supports_option_chain is True
    assert get_instrument("XAUUSD").supports_option_chain is False


def test_tickstory_ingest_resample_and_duckdb_roundtrip(tmp_path: Path) -> None:
    csv_1 = tmp_path / "part1.csv"
    csv_2 = tmp_path / "part2.csv"
    csv_1.write_text(
        "Date,Timestamp,Open,High,Low,Close,Volume\n"
        "20240102,00:00:00,2060.0,2061.0,2059.5,2060.5,10.0\n"
        "20240102,00:01:00,2060.5,2062.0,2060.0,2061.5,12.0\n",
        encoding="utf-8",
    )
    csv_2.write_text(
        "Date,Timestamp,Open,High,Low,Close,Volume\n"
        "20240102,00:01:00,2060.5,2062.0,2060.0,2061.5,12.0\n"
        "20240102,00:02:00,2061.5,2063.0,2061.0,2062.5,15.0\n"
        "20240102,00:05:00,2062.5,2064.0,2062.0,2063.5,20.0\n"
        "20240102,00:09:00,2063.5,2064.5,2063.0,2064.0,5.0\n",
        encoding="utf-8",
    )

    store = ParquetMarketStore(tmp_path / "parquet")
    reports = ingest_tickstory_xauusd(
        csv_paths=[csv_1, csv_2],
        store=store,
        symbol="XAUUSD",
        timeframes=[Timeframe.M1, Timeframe.M5],
    )

    assert reports["1m"].passed is True
    assert reports["1m"].total_rows == 5  # duplicate 00:01:00 deduplicated
    assert reports["5m"].passed is True
    assert reports["5m"].total_rows == 2

    engine = DuckDBMarketEngine(tmp_path / "parquet")
    summaries = engine.list_datasets()
    assert len(summaries) == 2

    bars_5m = engine.fetch_ohlcv("XAUUSD", Timeframe.M5, limit=10)
    assert len(bars_5m) == 2
    assert bars_5m[0].timestamp_utc.astimezone(UTC) == datetime(2024, 1, 2, 0, 0, tzinfo=UTC)
    assert bars_5m[0].open == 2060.0
    assert bars_5m[0].high == 2063.0
    assert bars_5m[0].close == 2062.5
    assert bars_5m[0].volume == 37.0


def test_qa_detects_invalid_ohlc(tmp_path: Path) -> None:
    store = ParquetMarketStore(tmp_path / "parquet")
    bad_df = pl.DataFrame(
        {
            "symbol": ["XAUUSD"],
            "timeframe": ["1m"],
            "timestamp_utc": [datetime(2024, 1, 2, 0, 0, tzinfo=UTC)],
            "open": [2000.0],
            "high": [1995.0],  # invalid: high < low
            "low": [1998.0],
            "close": [1999.0],
            "volume": [5.0],
            "source": ["test"],
        }
    )
    qa = store.validate_ohlcv(bad_df, "XAUUSD", "1m")
    assert qa.passed is False
    assert qa.invalid_ohlc_count == 1


def test_api_health_and_instruments() -> None:
    client = TestClient(app)
    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200
    assert res_health.json()["execution_mode"] == "PAPER_ONLY"

    res_inst = client.get("/api/v1/instruments")
    assert res_inst.status_code == 200
    assert any(item["symbol"] == "NAS100" for item in res_inst.json())
