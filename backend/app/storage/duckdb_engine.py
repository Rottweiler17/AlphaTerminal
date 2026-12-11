from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from backend.app.domain.market_data import DatasetSummary, OHLCVBar, Timeframe

_SAFE_SYMBOL = re.compile(r"^[A-Z0-9_]{1,32}$")


def _to_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class DuckDBMarketEngine:
    """Fast analytical query engine over AlphaTerminal Parquet partitions."""

    def __init__(self, parquet_root: Path) -> None:
        self.parquet_root = parquet_root

    def _glob_for(self, symbol: str, timeframe: str) -> str | None:
        # The path is interpolated into SQL: accept only plain symbol names.
        if not _SAFE_SYMBOL.fullmatch(symbol.upper()) or timeframe not in set(Timeframe):
            raise ValueError(f"Invalid symbol/timeframe: {symbol!r}/{timeframe!r}")
        base = self.parquet_root / f"symbol={symbol.upper()}" / f"timeframe={timeframe}"
        if not base.exists():
            return None
        files = list(base.rglob("*.parquet"))
        if not files:
            return None
        return str(base / "**" / "*.parquet").replace("\\", "/")

    def list_datasets(self) -> list[DatasetSummary]:
        if not self.parquet_root.exists():
            return []

        summaries: list[DatasetSummary] = []
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        try:
            for sym_dir in sorted(self.parquet_root.glob("symbol=*")):
                symbol = sym_dir.name.split("=", 1)[1]
                for tf_dir in sorted(sym_dir.glob("timeframe=*")):
                    timeframe = tf_dir.name.split("=", 1)[1]
                    files = list(tf_dir.rglob("*.parquet"))
                    if not files:
                        continue
                    glob_path = str(tf_dir / "**" / "*.parquet").replace("\\", "/")
                    row = con.execute(
                        f"""
                        SELECT
                            COUNT(*) AS cnt,
                            MIN(timestamp_utc) AS min_ts,
                            MAX(timestamp_utc) AS max_ts,
                            LIST(DISTINCT source) AS srcs
                        FROM read_parquet('{glob_path}')
                        """
                    ).fetchone()
                    size_mb = round(sum(f.stat().st_size for f in files) / (1024 * 1024), 3)
                    summaries.append(
                        DatasetSummary(
                            symbol=symbol,
                            timeframe=timeframe,
                            row_count=int(row[0]),
                            start_utc=_to_utc(row[1]),
                            end_utc=_to_utc(row[2]),
                            parquet_files=len(files),
                            total_size_mb=size_mb,
                            sources=list(row[3] or []),
                        )
                    )
        finally:
            con.close()
        return summaries

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> list[OHLCVBar]:
        glob_path = self._glob_for(symbol, timeframe.value)
        if not glob_path:
            return []

        clauses = ["1=1"]
        params: list[object] = []
        if start_utc is not None:
            clauses.append("timestamp_utc >= ?")
            params.append(start_utc)
        if end_utc is not None:
            clauses.append("timestamp_utc <= ?")
            params.append(end_utc)

        where_sql = " AND ".join(clauses)
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        try:
            rows = con.execute(
                f"""
                SELECT symbol, timeframe, timestamp_utc, open, high, low, close, volume, source,
                       spread
                FROM (
                    SELECT * FROM read_parquet('{glob_path}', union_by_name = true)
                    WHERE {where_sql}
                    ORDER BY timestamp_utc DESC
                    LIMIT ?
                ) sub
                ORDER BY timestamp_utc ASC
                """,
                [*params, limit],
            ).fetchall()
        finally:
            con.close()

        return [
            OHLCVBar(
                symbol=r[0],
                timeframe=Timeframe(r[1]),
                timestamp_utc=_to_utc(r[2]),
                open=float(r[3]),
                high=float(r[4]),
                low=float(r[5]),
                close=float(r[6]),
                volume=float(r[7]),
                source=str(r[8]),
                spread=None if r[9] is None else float(r[9]),
            )
            for r in rows
        ]
