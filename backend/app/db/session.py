from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def check_timescaledb_health() -> tuple[bool, str]:
    """Verify PostgreSQL connectivity and TimescaleDB extension availability."""
    try:
        with engine.connect() as conn:
            ext = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
            ).scalar()
            if not ext:
                return False, "TimescaleDB extension not installed"
            return True, f"TimescaleDB {ext} ready"
    except Exception as exc:
        return False, f"Database unavailable: {exc}"
