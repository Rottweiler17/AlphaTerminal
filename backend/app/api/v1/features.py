from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any

import polars as pl
from fastapi import APIRouter, HTTPException, Query

from backend.app.core.config import settings
from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.features.pipeline import FeatureStore, build_features
from backend.app.storage.parquet_store import ParquetMarketStore

router = APIRouter(prefix="/features", tags=["features"])


def _symbol(symbol: str) -> str:
    spec = get_instrument(symbol)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Instrument '{symbol}' not found")
    return spec.symbol


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return value


@router.get("/{symbol}/{timeframe}/manifest")
def get_manifest(symbol: str, timeframe: Timeframe) -> dict:
    manifest = FeatureStore(settings.features_root).manifest(_symbol(symbol), timeframe.value)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Features not built yet")
    return manifest


@router.get("/{symbol}/{timeframe}")
def get_features(
    symbol: str,
    timeframe: Timeframe,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    columns: Annotated[str | None, Query(description="Comma-separated column names")] = None,
    end_utc: Annotated[datetime | None, Query()] = None,
) -> list[dict]:
    df = FeatureStore(settings.features_root).read(_symbol(symbol), timeframe.value)
    if df is None:
        raise HTTPException(status_code=404, detail="Features not built yet")
    if end_utc is not None:
        df = df.filter(pl.col("timestamp_utc") <= end_utc)
    if columns:
        wanted = ["timestamp_utc", *[c.strip() for c in columns.split(",") if c.strip()]]
        unknown = [c for c in wanted if c not in df.columns]
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unknown columns: {unknown}")
        df = df.select(list(dict.fromkeys(wanted)))
    return [{k: _clean(v) for k, v in row.items()} for row in df.tail(limit).iter_rows(named=True)]


@router.post("/{symbol}/{timeframe}/build")
def build(symbol: str, timeframe: Timeframe) -> dict:
    sym = _symbol(symbol)
    try:
        df = build_features(sym, timeframe, ParquetMarketStore(settings.parquet_root))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FeatureStore(settings.features_root).write(df, sym, timeframe.value)
