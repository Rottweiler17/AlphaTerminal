from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings
from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import DataQualitySummary, DatasetSummary, Timeframe
from backend.app.ingestion.tickstory_importer import ingest_tickstory_xauusd
from backend.app.ingestion.yfinance_loader import sync_yfinance_symbol
from backend.app.storage.duckdb_engine import DuckDBMarketEngine
from backend.app.storage.parquet_store import ParquetMarketStore, ProvenanceError

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get("", response_model=list[DatasetSummary])
def list_datasets() -> list[DatasetSummary]:
    engine = DuckDBMarketEngine(settings.parquet_root)
    return engine.list_datasets()


@router.get("/{symbol}/{timeframe}/qa", response_model=DataQualitySummary)
def get_dataset_qa(symbol: str, timeframe: Timeframe) -> DataQualitySummary:
    spec = get_instrument(symbol)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Instrument '{symbol}' not found")
    qa = ParquetMarketStore(settings.parquet_root).read_qa_manifest(spec.symbol, timeframe.value)
    if qa is None:
        raise HTTPException(status_code=404, detail="No QA report stored; re-run ingestion")
    return qa


@router.post("/ingest/tickstory-xauusd", response_model=dict[str, DataQualitySummary])
def run_tickstory_xauusd_ingest() -> dict[str, DataQualitySummary]:
    store = ParquetMarketStore(settings.parquet_root)
    try:
        return ingest_tickstory_xauusd(
            csv_paths=[settings.legacy_xauusd_2018_2020, settings.legacy_xauusd_2021_2025],
            store=store,
            symbol="XAUUSD",
        )
    except ProvenanceError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/sync/{symbol}/{timeframe}", response_model=DataQualitySummary)
def sync_symbol_from_yfinance(symbol: str, timeframe: Timeframe) -> DataQualitySummary:
    store = ParquetMarketStore(settings.parquet_root)
    try:
        return sync_yfinance_symbol(symbol=symbol, timeframe=timeframe, store=store)
    except ProvenanceError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
