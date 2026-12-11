"""Pre-trade gate: Monte Carlo/sizing maths, analog causality, verdict rules."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.features.pipeline import compute_bar_features
from backend.app.pretrade.analogs import find_analogs
from backend.app.pretrade.engine import evaluate
from backend.app.pretrade.models import TradeSpec
from backend.app.pretrade.simulation import monte_carlo, size_position

XAU = get_instrument("XAUUSD")


def test_monte_carlo_matches_outcome_distribution() -> None:
    r = np.array([2.0] * 40 + [-1.0] * 60)  # 40% win at 2R: EV +0.2R, breakeven 33.3%
    mc = monte_carlo(r, np.full(100, 0.5), risk_pct=0.5, paths=20000)
    assert mc is not None
    assert mc.p_win == pytest.approx(0.40, abs=0.02)
    assert mc.expectancy_r == pytest.approx(0.20, abs=0.03)
    assert mc.breakeven_win_rate == pytest.approx(1 / 3, abs=1e-3)
    assert mc.risk_of_ruin_100 < 0.01  # 0.5% risk, positive EV: 20% DD very unlikely
    assert monte_carlo(r[:10], r[:10], 0.5) is None  # too few outcomes


def test_sizing_kelly_capped_and_lots() -> None:
    r = np.array([2.0] * 40 + [-1.0] * 60)  # Kelly = 0.4 - 0.6/2 = 0.10
    s = size_position(
        XAU, entry=2000.0, stop=1995.0, account_equity=10_000, max_risk_pct=0.5, r_outcomes=r
    )
    assert s.kelly_fraction == pytest.approx(0.10)
    assert s.risk_pct == pytest.approx(0.5)  # quarter Kelly 2.5% capped at 0.5%
    assert s.risk_amount == pytest.approx(50.0)
    assert s.units == pytest.approx(10.0)  # $50 / $5 per oz
    assert s.lots == pytest.approx(0.10)  # 100 oz per lot
    neg = size_position(XAU, 2000.0, 1995.0, 10_000, 0.5, np.array([1.0] * 20 + [-1.0] * 80))
    assert neg.risk_pct == 0.0  # negative Kelly: no size


def test_analogs_only_use_trades_exited_before_the_bar() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    n = 200
    hist = pl.DataFrame(
        {
            "exit_utc": [t0 + timedelta(hours=i) for i in range(n)],
            "side": [1] * n,
            "setup": ["sweep_fvg"] * n,
            "r_net": [float(i) for i in range(n)],  # r_net encodes the row index
            "mae_r": [0.5] * n,
            "mfe_r": [1.0] * n,
            "atr_z": np.linspace(-1, 1, n),
        }
    )
    cutoff = t0 + timedelta(hours=100)
    res = find_analogs(hist, {"atr_z": 0.9}, side=1, setup="sweep_fvg", before=cutoff, k=50)
    assert len(res.r_net) == 50
    assert res.r_net.max() < 100  # nothing that exited at/after the cutoff


def _features(n: int = 2500) -> pl.DataFrame:
    rng = np.random.default_rng(5)
    t0 = datetime(2024, 1, 8, tzinfo=UTC)
    ts = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    close = 2000 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    bars = pl.DataFrame(
        {
            "symbol": "XAUUSD",
            "timeframe": "15m",
            "timestamp_utc": ts,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 100.0,
            "source": "synthetic",
        }
    ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))
    return compute_bar_features(bars, Timeframe.M15, XAU.calendar).with_columns(
        data_ok=pl.lit(True)
    )


def test_verdicts_blocked_wait_and_never_approved_without_validated_model(tmp_path: Path) -> None:
    feats = _features()
    at = feats["timestamp_utc"][-10]
    close = feats.filter(pl.col("timestamp_utc") == at)["close"][0]
    trade = TradeSpec(side=1, stop=close - 5, target=close + 10)

    # Data gap -> BLOCKED regardless of anything else.
    bad = feats.with_columns(data_ok=pl.lit(False))
    rep = evaluate("XAUUSD", Timeframe.M15, bad, None, tmp_path, at_utc=at, trade=trade)
    assert rep.verdict == "BLOCKED"

    # Positive analog history but no validated model -> at best RESEARCH_ONLY.
    n = 300
    hist = pl.DataFrame(
        {
            "exit_utc": [at - timedelta(days=1)] * n,
            "side": [1] * n,
            "setup": ["manual"] * n,
            "r_net": [2.0] * 150 + [-1.0] * 150,
            "mae_r": [0.5] * n,
            "mfe_r": [2.0] * n,
        }
    )
    rep = evaluate("XAUUSD", Timeframe.M15, feats, hist, tmp_path, at_utc=at, trade=trade)
    assert rep.verdict in ("RESEARCH_ONLY", "WAIT")
    assert rep.verdict != "APPROVED"
    assert rep.analogs is not None and rep.analogs.expectancy_r == pytest.approx(0.5)
    assert rep.monte_carlo is not None
    assert {t.side for t in rep.theses} == {"LONG", "SHORT", "WAIT"}
    assert any(c.name == "news_blackout" and c.status == "SKIP" for c in rep.checks)

    # Live mode on old data -> stale feed -> BLOCKED.
    rep = evaluate(
        "XAUUSD", Timeframe.M15, feats, hist, tmp_path, trade=trade, now=at + timedelta(days=3)
    )
    assert rep.verdict == "BLOCKED"
    assert any(c.name == "feed_freshness" and c.status == "FAIL" for c in rep.checks)
