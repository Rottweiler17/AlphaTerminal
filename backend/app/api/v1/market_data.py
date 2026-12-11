from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query

from backend.app.core.config import settings
from backend.app.domain.market_data import OHLCVBar, Timeframe
from backend.app.storage.duckdb_engine import DuckDBMarketEngine

router = APIRouter(prefix="/market-data", tags=["market-data"])


@router.get("/ohlcv", response_model=list[OHLCVBar])
def get_ohlcv(
    symbol: Annotated[str, Query(description="Canonical symbol, e.g. XAUUSD, NAS100, NIFTY")],
    timeframe: Annotated[Timeframe, Query()] = Timeframe.M15,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    start_utc: Annotated[datetime | None, Query()] = None,
    end_utc: Annotated[datetime | None, Query()] = None,
) -> list[OHLCVBar]:
    engine = DuckDBMarketEngine(settings.parquet_root)
    return engine.fetch_ohlcv(
        symbol=symbol,
        timeframe=timeframe,
        limit=limit,
        start_utc=start_utc,
        end_utc=end_utc,
    )
