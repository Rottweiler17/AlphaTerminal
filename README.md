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
```
