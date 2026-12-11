from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import (
    datasets,
    features,
    health,
    instruments,
    market_data,
    pretrade,
    research,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(instruments.router)
api_router.include_router(datasets.router)
api_router.include_router(market_data.router)
api_router.include_router(features.router)
api_router.include_router(pretrade.router)
api_router.include_router(research.router)
