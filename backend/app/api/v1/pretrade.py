from __future__ import annotations

from datetime import datetime
from functools import lru_cache

import polars as pl
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.features.pipeline import FeatureStore
from backend.app.pretrade.engine import evaluate
from backend.app.pretrade.models import PreTradeReport, TradeSpec

router = APIRouter(prefix="/pretrade", tags=["pretrade"])


class EvaluateRequest(BaseModel):
    symbol: str
    timeframe: Timeframe = Timeframe.M15
    at_utc: datetime | None = Field(None, description="Replay a historical bar; omit for live")
    trade: TradeSpec | None = None
    account_equity: float = Field(10_000.0, gt=0)
    max_risk_pct: float = Field(0.5, gt=0, le=2.0)
    daily_pnl_pct: float = 0.0


@lru_cache(maxsize=16)
def _history(symbol: str, timeframe: str, mtime: float) -> pl.DataFrame | None:
    path = settings.models_root / "datasets" / f"{symbol}_{timeframe}.parquet"
    return pl.read_parquet(path) if path.exists() else None


def _load_history(symbol: str, timeframe: str) -> pl.DataFrame | None:
    path = settings.models_root / "datasets" / f"{symbol}_{timeframe}.parquet"
    return _history(symbol, timeframe, path.stat().st_mtime) if path.exists() else None


@router.post("/evaluate", response_model=PreTradeReport)
def evaluate_trade(req: EvaluateRequest) -> PreTradeReport:
    spec = get_instrument(req.symbol)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Instrument '{req.symbol}' not found")
    features = FeatureStore(settings.features_root).read(spec.symbol, req.timeframe.value)
    if features is None:
        raise HTTPException(status_code=404, detail="Features not built for this market/timeframe")
    try:
        return evaluate(
            spec.symbol,
            req.timeframe,
            features,
            _load_history(spec.symbol, req.timeframe.value),
            settings.models_root,
            at_utc=req.at_utc,
            trade=req.trade,
            account_equity=req.account_equity,
            max_risk_pct=req.max_risk_pct,
            daily_pnl_pct=req.daily_pnl_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
