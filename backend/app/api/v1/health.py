from __future__ import annotations

from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.db.session import check_timescaledb_health

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "execution_mode": settings.execution_mode,
    }


@router.get("/ready")
def readiness() -> dict[str, object]:
    db_ok, db_msg = check_timescaledb_health()
    return {
        "status": "ready" if db_ok else "degraded",
        "timescaledb": {"ok": db_ok, "detail": db_msg},
        "parquet_root_exists": settings.parquet_root.exists(),
        "execution_mode": settings.execution_mode,
    }
