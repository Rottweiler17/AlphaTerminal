"""Pre-trade Monte Carlo (bootstrap of cost-inclusive analog outcomes) and risk sizing."""

from __future__ import annotations

import numpy as np

from backend.app.domain.instruments import InstrumentSpec
from backend.app.pretrade.models import MonteCarloResult, Sizing


def monte_carlo(
    r_outcomes: np.ndarray,
    mae_r: np.ndarray,
    risk_pct: float,
    paths: int = 5000,
    horizon: int = 100,
    ruin_drawdown_pct: float = 20.0,
    seed: int = 11,
) -> MonteCarloResult | None:
    """Bootstrap single-trade outcomes, and 100-trade equity paths at ``risk_pct``."""
    r = r_outcomes[np.isfinite(r_outcomes)]
    if len(r) < 20:
        return None
    rng = np.random.default_rng(seed)
    single = rng.choice(r, size=paths, replace=True)
    wins = r[r > 0]
    avg_win = wins.mean() if len(wins) else 0.0
    losses = r[r <= 0]
    avg_loss = -losses.mean() if len(losses) else 1.0
    breakeven = avg_loss / (avg_win + avg_loss) if (avg_win + avg_loss) > 0 else 1.0

    seq = rng.choice(r, size=(paths, horizon), replace=True) * (risk_pct / 100.0)
    equity = np.cumprod(1 + seq, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((paths, 1)), equity], axis=1), axis=1)
    drawdown = 1 - np.concatenate([np.ones((paths, 1)), equity], axis=1) / peak
    ruined = (drawdown.max(axis=1) >= ruin_drawdown_pct / 100.0).mean()
    mae = mae_r[np.isfinite(mae_r)]
    return MonteCarloResult(
        paths=paths,
        p_win=round(float((single > 0).mean()), 4),
        expectancy_r=round(float(single.mean()), 4),
        r_p5=round(float(np.quantile(single, 0.05)), 3),
        r_p50=round(float(np.quantile(single, 0.5)), 3),
        r_p95=round(float(np.quantile(single, 0.95)), 3),
        mae_p95_r=round(float(np.quantile(mae, 0.95)), 3) if len(mae) else None,
        breakeven_win_rate=round(float(breakeven), 4),
        risk_of_ruin_100=round(float(ruined), 4),
        ruin_drawdown_pct=ruin_drawdown_pct,
    )


def size_position(
    spec: InstrumentSpec,
    entry: float,
    stop: float,
    account_equity: float,
    max_risk_pct: float,
    r_outcomes: np.ndarray | None,
    kelly_scale: float = 0.25,
) -> Sizing:
    """Fractional-Kelly risk (capped at ``max_risk_pct``) converted to units and lots."""
    kelly = None
    risk_pct = max_risk_pct
    if r_outcomes is not None and len(r_outcomes) >= 20:
        wins, losses = r_outcomes[r_outcomes > 0], r_outcomes[r_outcomes <= 0]
        if len(wins) and len(losses):
            p = len(wins) / len(r_outcomes)
            b = wins.mean() / -losses.mean()
            kelly = p - (1 - p) / b
            risk_pct = float(np.clip(kelly * kelly_scale * 100, 0.0, max_risk_pct))
    risk_amount = account_equity * risk_pct / 100.0
    per_unit = abs(entry - stop)
    units = risk_amount / per_unit if per_unit > 0 else 0.0
    lots = units / spec.contract_multiplier if spec.contract_multiplier else units
    return Sizing(
        account_equity=account_equity,
        risk_pct=round(risk_pct, 3),
        kelly_fraction=round(float(kelly), 4) if kelly is not None else None,
        risk_amount=round(risk_amount, 2),
        units=round(units, 4),
        lots=round(lots, 2),
    )
