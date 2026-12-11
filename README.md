# AlphaTerminal

Institutional Multi-Angle Trading Intelligence, Pre-Trade Simulation & Execution Terminal.

## V1 Markets
- **Global / CFD / Futures:** `XAUUSD`, `NAS100` (`NQ`), plus cross-asset context (`DXY`, `US10Y`, `VIX`)
- **Indian Indices & F&O:** `NIFTY`, `BANKNIFTY`, `FINNIFTY` (Spot, Futures, Option Chain analytics)

## Safety Invariant
- Default mode is strictly `PAPER_ONLY`. Live broker/MT5 execution stays locked behind explicit armed risk gates and validated walk-forward approval.

## Quick Start
```powershell
uv sync
docker compose up -d
uv run uvicorn backend.app.main:app --reload --port 8010
cd frontend && npm install && npm run dev   # http://localhost:3010
```

## Research pipeline
```powershell
uv run python scripts/ingest_v1_data.py        # data vault (MT5 exports, Tickstory, yfinance)
uv run python scripts/build_features.py        # Phase 1 feature store
uv run python scripts/run_backtests.py         # Phase 2 strategy zoo baseline
uv run python scripts/run_meta_labeling.py     # Phase 3 meta models + promotion gate
```
Terminal views: `/terminal` (chart + pre-trade gate, click a bar to replay), `/backtest`, `/models`, `/data`.

## Data Conventions
- Intraday bars: UTC open time, aligned to the instrument's session anchor. D1 bars: trading date at 00:00 UTC (gold day ends 17:00 NY). Use the previous D1 bar in features.
- Partial bars are never stored. yfinance intraday syncs merge with stored history; datasets are single-source.
- QA report per dataset: `GET /api/v1/datasets/{symbol}/{timeframe}/qa` (gaps, coverage, spikes).
- Sources are declared per symbol in `backend/app/ingestion/recipes.py` (MT5 exports in `data/`, Tickstory backfill, yfinance).
- Rebuild the vault: `uv run python scripts/ingest_v1_data.py [SYMBOL ...]` or `POST /api/v1/datasets/ingest/{symbol}`
