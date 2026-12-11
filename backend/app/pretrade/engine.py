"""Pre-trade decision gate: checklist -> candidate -> counterfactual theses -> analogs ->
Monte Carlo -> model votes -> sizing -> grade and verdict.

APPROVED requires a meta model that passed the Phase 3 promotion gate. Otherwise the best
possible verdict is RESEARCH_ONLY, whatever the score.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from backend.app.backtest.engine import CostModel
from backend.app.domain.instruments import InstrumentSpec, get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import TIMEFRAME_MINUTES
from backend.app.ml.dataset import SETUPS
from backend.app.ml.registry import load_meta_model
from backend.app.pretrade.analogs import find_analogs
from backend.app.pretrade.models import (
    AnalogSummary,
    Candidate,
    CheckResult,
    ModelVote,
    PreTradeReport,
    Thesis,
    TradeSpec,
)
from backend.app.pretrade.simulation import monte_carlo, size_position
from backend.app.strategies.zoo import STRATEGIES

MAX_SPREAD_ATR_FAIL = 0.25
MAX_SPREAD_ATR_WARN = 0.10
DAILY_LOSS_LIMIT_PCT = -3.0
STRATEGY_LOOKBACK_BARS = 3000
NEW_YORK = ZoneInfo("America/New_York")


def _f(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _checks(
    row: dict,
    spec: InstrumentSpec,
    tf: Timeframe,
    mode: str,
    now: datetime,
    daily_pnl_pct: float,
) -> list[CheckResult]:
    out: list[CheckResult] = []
    out.append(
        CheckResult(
            name="data_integrity",
            status="PASS" if row.get("data_ok") else "FAIL",
            detail="No expected bars missing in the last 48 bars"
            if row.get("data_ok")
            else "Recent data gap: features near this bar are unreliable",
        )
    )
    bar_close = row["timestamp_utc"] + timedelta(minutes=TIMEFRAME_MINUTES[tf])
    if mode == "live":
        age = (now - bar_close).total_seconds()
        limit = 2 * TIMEFRAME_MINUTES[tf] * 60
        out.append(
            CheckResult(
                name="feed_freshness",
                status="PASS" if age <= limit else "FAIL",
                detail=f"Last closed bar is {age / 60:.0f} min old (limit {limit / 60:.0f} min)",
            )
        )
    else:
        out.append(
            CheckResult(
                name="feed_freshness",
                status="SKIP",
                detail="Historical replay: freshness not applicable",
            )
        )
    atr = _f(row, "atr")
    bar_spread = _f(row, "spread")
    spread = bar_spread if bar_spread else spec.typical_spread_ticks * spec.tick_size
    if atr:
        ratio = spread / atr
        status = (
            "FAIL"
            if ratio > MAX_SPREAD_ATR_FAIL
            else "WARN"
            if ratio > MAX_SPREAD_ATR_WARN
            else "PASS"
        )
        src = "bar" if bar_spread else "typical"
        out.append(
            CheckResult(
                name="spread", status=status, detail=f"{src} spread {spread:.5g} = {ratio:.2f}x ATR"
            )
        )
    atr_z = _f(row, "atr_z")
    if atr_z is not None:
        out.append(
            CheckResult(
                name="volatility_regime",
                status="WARN" if abs(atr_z) > 3 else "PASS",
                detail=f"ATR z-score {atr_z:+.2f}" + (" (extreme)" if abs(atr_z) > 3 else ""),
            )
        )
    out.append(
        CheckResult(
            name="news_blackout",
            status="SKIP",
            detail="Economic calendar not connected: check manually",
        )
    )
    out.append(
        CheckResult(
            name="daily_loss_limit",
            status="PASS" if daily_pnl_pct > DAILY_LOSS_LIMIT_PCT else "FAIL",
            detail=f"Day P&L {daily_pnl_pct:+.2f}% (limit {DAILY_LOSS_LIMIT_PCT:.1f}%)",
        )
    )
    return out


def _reasons(row: dict, side: int) -> tuple[list[str], list[str]]:
    """Transparent evidence for/against a direction from the feature row."""
    sup: list[str] = []
    con: list[str] = []

    def add(cond: bool | None, text_for: str, text_against: str) -> None:
        if cond is None:
            return
        (sup if cond else con).append(text_for if cond else text_against)

    for tf in ("4h", "1h"):
        t = _f(row, f"{tf}_trend")
        if t:
            add(
                t * side > 0,
                f"{tf.upper()} structure trend aligned",
                f"{tf.upper()} structure trend opposes",
            )
    pd_ = _f(row, "premium_discount")
    if pd_ is not None:
        add(
            (pd_ < 0.5) if side == 1 else (pd_ > 0.5),
            f"Price in {'discount' if side == 1 else 'premium'} of swing range ({pd_:.2f})",
            f"Price in {'premium' if side == 1 else 'discount'} of swing range ({pd_:.2f})",
        )
    for name in ("asia", "london", "pd"):
        if row.get(f"sweep_{name}_{'low' if side == 1 else 'high'}"):
            sup.append(f"{name.upper()} {'low' if side == 1 else 'high'} liquidity swept")
    if row.get("fvg_new_bull" if side == 1 else "fvg_new_bear"):
        sup.append(f"New {'bullish' if side == 1 else 'bearish'} FVG (displacement)")
    vz = _f(row, "vwap_z")
    if vz is not None and abs(vz) > 2:
        add(
            vz * side < 0,
            f"Stretched {abs(vz):.1f} sigma from VWAP (reversion room)",
            f"Already {abs(vz):.1f} sigma extended in trade direction",
        )
    h = _f(row, "hurst")
    if h is not None:
        if h > 0.55:
            sup.append(f"Persistent regime (Hurst {h:.2f})")
        elif h < 0.45:
            con.append(f"Mean-reverting regime (Hurst {h:.2f})")
    return sup, con


def _candidates_at_bar(features: pl.DataFrame, bar_ts: datetime) -> list[tuple[str, object]]:
    window = features.filter(pl.col("timestamp_utc") <= bar_ts).tail(STRATEGY_LOOKBACK_BARS)
    found = []
    for name, strat in STRATEGIES.items():
        for sig in strat.fn(window, strat.params):
            if sig.timestamp_utc == bar_ts:
                found.append((name, sig))
    return found


def _meta_row(
    row: dict, side: int, setup: str, close: float, stop: float, target: float, costs: CostModel
) -> dict:
    ny = row["timestamp_utc"].astimezone(NEW_YORK)
    minute = ny.hour * 60 + ny.minute
    risk = abs(close - stop)
    out = {k: _f(row, k) for k in row}
    out.update(
        {
            "side": side,
            "sig_risk_atr": risk / row["atr"] if row.get("atr") else None,
            "sig_rr": abs(target - close) / risk if risk else None,
            "sig_cost_share": (costs.spread + 2 * costs.slippage) / risk if risk else None,
            "tod_sin": math.sin(2 * math.pi * minute / 1440),
            "tod_cos": math.cos(2 * math.pi * minute / 1440),
            "weekday": ny.isoweekday(),
            **{f"setup_{s}": float(s == setup) for s in SETUPS},
        }
    )
    return out


def evaluate(
    symbol: str,
    timeframe: Timeframe,
    features: pl.DataFrame,
    history: pl.DataFrame | None,
    models_root: Path,
    at_utc: datetime | None = None,
    trade: TradeSpec | None = None,
    account_equity: float = 10_000.0,
    max_risk_pct: float = 0.5,
    daily_pnl_pct: float = 0.0,
    now: datetime | None = None,
) -> PreTradeReport:
    spec = get_instrument(symbol)
    if spec is None:
        raise ValueError(f"Unknown instrument {symbol}")
    now = now or datetime.now(UTC)
    mode = "replay" if at_utc is not None else "live"
    rows = features.filter(pl.col("timestamp_utc") <= (at_utc or now)).tail(1)
    if rows.height == 0:
        raise ValueError("No feature bar at or before the requested time")
    row = rows.row(0, named=True)
    bar_ts = row["timestamp_utc"]
    eval_time = bar_ts + timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    costs = CostModel.for_instrument(spec)
    checks = _checks(row, spec, timeframe, mode, now, daily_pnl_pct)
    notes: list[str] = []

    # 1. Candidate trade (manual, else the best zoo setup firing on this bar).
    close = float(row["close"])
    atr = _f(row, "atr") or 0.0
    cand_specs: list[tuple[str, int, float, float]] = []
    if trade is not None:
        cand_specs.append((trade.setup, trade.side, trade.stop, trade.target))
    else:
        for name, sig in _candidates_at_bar(features, bar_ts):
            cand_specs.append((name, sig.side, sig.stop, sig.target))
    if not cand_specs:
        notes.append(
            "No zoo setup fires on this bar; directions scored with a generic "
            "1.5 ATR stop / 2R target bracket for comparison only"
        )

    # 2. Counterfactual: evaluate both directions.
    theses: list[Thesis] = []
    side_eval: dict[int, dict] = {}
    for side in (1, -1):
        spec_for_side = next((c for c in cand_specs if c[1] == side), None)
        if spec_for_side:
            setup, _, stop, target = spec_for_side
        else:
            setup, stop = "manual", close - side * 1.5 * atr
            target = close + side * 3.0 * atr
        query = _meta_row(row, side, setup, close, stop, target, costs)
        analog = (
            find_analogs(history, query, side, setup, eval_time) if history is not None else None
        )
        r = analog.r_net if analog is not None else np.array([])
        ev = float(r.mean()) if len(r) >= 20 else None
        pw = float((r > 0).mean()) if len(r) >= 20 else None
        sup, con = _reasons(row, side)
        swing = _f(row, "last_swing_low" if side == 1 else "last_swing_high")
        invalid = (
            f"{timeframe.value} close {'below' if side == 1 else 'above'} {stop:.5g} "
            f"(stop)" + (f"; structure fails beyond swing {swing:.5g}" if swing else "")
        )
        score = 50.0 if ev is None else float(np.clip(50 + 150 * ev, 0, 100))
        score = float(np.clip(score + 3 * (len(sup) - len(con)), 0, 100))
        theses.append(
            Thesis(
                side="LONG" if side == 1 else "SHORT",
                score=round(score, 1),
                expectancy_r=None if ev is None else round(ev, 4),
                p_win=None if pw is None else round(pw, 4),
                supports=sup,
                conflicts=con,
                invalidation=invalid,
            )
        )
        side_eval[side] = {
            "setup": setup,
            "stop": stop,
            "target": target,
            "analog": analog,
            "query": query,
            "ev": ev,
            "has_candidate": spec_for_side is not None,
        }

    best_side = max(
        (1, -1), key=lambda s: (side_eval[s]["has_candidate"], side_eval[s]["ev"] or -9)
    )
    best = side_eval[best_side]
    any_fail = any(c.status == "FAIL" for c in checks)
    wait_reasons = []
    if any_fail:
        wait_reasons.append("Hard pre-trade check failed")
    if not best["has_candidate"]:
        wait_reasons.append("No qualifying setup on this bar")
    if (best["ev"] or 0) <= 0:
        wait_reasons.append("No positive expectancy among historical analogs")
    wait_score = float(np.clip(40 + 20 * len(wait_reasons), 0, 100))
    theses.append(Thesis(side="WAIT", score=wait_score, supports=wait_reasons))

    # 3. Candidate details, analogs, Monte Carlo, model votes, sizing.
    candidate = None
    analog_summary = None
    mc = None
    sizing = None
    votes: list[ModelVote] = []
    model = load_meta_model(models_root, spec.symbol, timeframe.value)
    if best["has_candidate"]:
        risk = abs(close - best["stop"])
        candidate = Candidate(
            setup=best["setup"],
            side=best_side,
            entry_ref=close,
            stop=best["stop"],
            target=best["target"],
            rr=round(abs(best["target"] - close) / risk, 2),
            risk_atr=round(risk / atr, 2) if atr else 0.0,
        )
        a = best["analog"]
        if a is not None and len(a.r_net):
            analog_summary = AnalogSummary(
                n=len(a.r_net),
                win_rate=round(float((a.r_net > 0).mean()), 4),
                expectancy_r=round(float(a.r_net.mean()), 4),
                median_mfe_r=round(float(np.median(a.mfe_r)), 3),
                median_mae_r=round(float(np.median(a.mae_r)), 3),
                matched_on=a.matched_on,
            )
            mc = monte_carlo(a.r_net, a.mae_r, max_risk_pct)
            votes.append(
                ModelVote(
                    name="empirical_analogs",
                    p_win=analog_summary.win_rate,
                    expectancy_r=analog_summary.expectancy_r,
                    status="NON_PARAMETRIC",
                    detail=f"{a.matched_on}; exited before {eval_time:%Y-%m-%d}",
                )
            )
        if model is not None:
            p, ev = model.predict(best["query"])
            lg = model.walk_forward.get("lgbm", {}).get("metrics", {})
            votes.append(
                ModelVote(
                    name=model.name,
                    p_win=round(p, 4),
                    expectancy_r=round(ev, 4),
                    status="VALIDATED" if model.validated else "RESEARCH_ONLY",
                    detail=f"OOS AUC {lg.get('auc')}, DSR {lg.get('dsr', {}).get('dsr')}",
                )
            )
            if mode == "replay":
                notes.append(
                    "Meta model was trained on all history: its vote in replay is "
                    "in-sample. Use analogs (strictly causal) for replay judgement."
                )
        sizing = size_position(
            spec,
            close,
            best["stop"],
            account_equity,
            max_risk_pct,
            a.r_net if a is not None else None,
        )
    else:
        votes.append(
            ModelVote(name="meta_model", p_win=None, expectancy_r=None, status="NO_CANDIDATE")
        )

    # 4. Score, grade, verdict.
    ev = best["ev"]
    checks_pts = 20.0 if not any_fail else 0.0
    checks_pts -= 3.0 * sum(c.status == "WARN" for c in checks)
    ev_pts = 0.0 if ev is None else float(np.clip(ev / 0.3, 0, 1) * 40)
    edge_pts = 0.0
    if mc is not None:
        edge_pts = float(np.clip((mc.p_win - mc.breakeven_win_rate) / 0.15, 0, 1) * 20)
    align = sum(1 for tf in ("4h", "1h") if (_f(row, f"{tf}_trend") or 0) * best_side > 0)
    align_pts = 5.0 * align
    n_pts = 10.0 if analog_summary and analog_summary.n >= 50 else 0.0
    score = round(max(checks_pts + ev_pts + edge_pts + align_pts + n_pts, 0.0), 1)
    if not candidate:
        score = min(score, 40.0)
    grade = (
        "A+"
        if score >= 85
        else "A"
        if score >= 75
        else "B"
        if score >= 65
        else "C"
        if score >= 50
        else "REJECT"
    )

    if any_fail:
        verdict = "BLOCKED"
    elif candidate is None or (ev or 0) <= 0 or grade in ("C", "REJECT"):
        verdict = "WAIT"
    elif model is None or not model.validated:
        verdict = "RESEARCH_ONLY"
        notes.append(
            "No validated model for this market (Phase 3 promotion gate): "
            "evidence shown for research, not as an approval"
        )
    else:
        verdict = "APPROVED"

    return PreTradeReport(
        symbol=spec.symbol,
        timeframe=timeframe.value,
        bar_utc=bar_ts,
        evaluated_at_utc=now if mode == "live" else eval_time,
        mode=mode,
        checks=checks,
        candidate=candidate,
        theses=theses,
        analogs=analog_summary,
        monte_carlo=mc,
        model_votes=votes,
        sizing=sizing,
        score=score,
        grade=grade,
        verdict=verdict,
        notes=notes,
    )
