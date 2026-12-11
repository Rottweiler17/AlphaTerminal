from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["PASS", "WARN", "FAIL", "SKIP"]
Verdict = Literal["APPROVED", "RESEARCH_ONLY", "WAIT", "BLOCKED"]
Grade = Literal["A+", "A", "B", "C", "REJECT"]


class TradeSpec(BaseModel):
    side: Literal[1, -1]
    stop: float
    target: float
    entry: float | None = Field(None, description="Reference entry; default = bar close")
    setup: str = "manual"


class CheckResult(BaseModel):
    name: str
    status: CheckStatus
    detail: str


class Candidate(BaseModel):
    setup: str
    side: int
    entry_ref: float
    stop: float
    target: float
    rr: float
    risk_atr: float


class AnalogSummary(BaseModel):
    n: int
    win_rate: float | None = None
    expectancy_r: float | None = None
    median_mfe_r: float | None = None
    median_mae_r: float | None = None
    matched_on: str = ""


class Thesis(BaseModel):
    side: Literal["LONG", "SHORT", "WAIT"]
    score: float
    expectancy_r: float | None = None
    p_win: float | None = None
    supports: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    invalidation: str | None = None


class MonteCarloResult(BaseModel):
    paths: int
    p_win: float
    expectancy_r: float
    r_p5: float
    r_p50: float
    r_p95: float
    mae_p95_r: float | None
    breakeven_win_rate: float
    risk_of_ruin_100: float
    ruin_drawdown_pct: float


class ModelVote(BaseModel):
    name: str
    p_win: float | None
    expectancy_r: float | None
    status: str
    detail: str = ""


class Sizing(BaseModel):
    account_equity: float
    risk_pct: float
    kelly_fraction: float | None
    risk_amount: float
    units: float
    lots: float


class PreTradeReport(BaseModel):
    symbol: str
    timeframe: str
    bar_utc: datetime
    evaluated_at_utc: datetime
    mode: Literal["live", "replay"]
    checks: list[CheckResult]
    candidate: Candidate | None
    theses: list[Thesis]
    analogs: AnalogSummary | None
    monte_carlo: MonteCarloResult | None
    model_votes: list[ModelVote]
    sizing: Sizing | None
    score: float
    grade: Grade
    verdict: Verdict
    notes: list[str] = Field(default_factory=list)
