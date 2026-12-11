"""Execution simulator: fills, bid/ask, stop-first ambiguity, gaps, time exits, R math."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from backend.app.backtest.engine import CostModel, PathData, Signal, run_backtest
from backend.app.backtest.metrics import summarize

T0 = datetime(2024, 1, 8, 10, 0, tzinfo=UTC)


def _path(bars: list[tuple[float, float, float, float]]) -> PathData:
    return PathData(
        pl.DataFrame(
            {
                "timestamp_utc": [T0 + timedelta(minutes=i) for i in range(len(bars))],
                "open": [float(b[0]) for b in bars],
                "high": [float(b[1]) for b in bars],
                "low": [float(b[2]) for b in bars],
                "close": [float(b[3]) for b in bars],
            }
        ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))
    )


def _sig(side: int, stop: float, target: float, hold: int = 60, at_minute: int = 0) -> Signal:
    # Signal known at the close of the 1-minute bar *before* entry (signal_bar_minutes=1).
    return Signal(
        timestamp_utc=T0 + timedelta(minutes=at_minute - 1),
        side=side,
        stop=stop,
        target=target,
        max_hold_minutes=hold,
        setup="test",
        atr=0.0,
    )


NO_COST = CostModel(spread=0.0, stop_slippage_atr=0.0)


def test_long_target_hit_with_spread_paid_at_entry() -> None:
    path = _path([(100, 100.5, 99.8, 100.2), (100.2, 102.2, 100.1, 102.0)])
    costs = CostModel(spread=0.2, stop_slippage_atr=0.0)
    tr = run_backtest([_sig(1, stop=99.0, target=102.0)], 1, path, costs).row(0, named=True)
    assert tr["entry"] == pytest.approx(100.2)  # ask = open 100 + spread 0.2
    assert tr["exit_reason"] == "target" and tr["exit"] == pytest.approx(102.0)
    assert tr["r_net"] == pytest.approx((102.0 - 100.2) / (100.2 - 99.0))


def test_stop_assumed_first_when_both_touched_in_one_bar() -> None:
    path = _path([(100, 103, 98, 101)])
    tr = run_backtest([_sig(1, stop=99.0, target=102.0)], 1, path, NO_COST).row(0, named=True)
    assert tr["exit_reason"] == "stop" and tr["r_net"] == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open() -> None:
    path = _path([(100, 100.5, 99.5, 100.0), (97.0, 97.5, 96.5, 97.2)])
    tr = run_backtest([_sig(1, stop=99.0, target=105.0)], 1, path, NO_COST).row(0, named=True)
    assert tr["exit_reason"] == "stop_gap"
    assert tr["exit"] == pytest.approx(97.0)
    assert tr["r_net"] == pytest.approx(-3.0)


def test_short_stop_triggers_on_ask() -> None:
    # Bid high 100.9 never reaches the 101 stop, but ask (bid + 0.2) does.
    path = _path([(100, 100.2, 99.9, 100.0), (100.0, 100.9, 99.9, 100.5)])
    costs = CostModel(spread=0.2, stop_slippage_atr=0.0)
    tr = run_backtest([_sig(-1, stop=101.0, target=98.0)], 1, path, costs).row(0, named=True)
    assert tr["entry"] == pytest.approx(100.0)  # shorts sell at bid
    assert tr["exit_reason"] == "stop" and tr["exit"] == pytest.approx(101.0)


def test_time_exit_and_one_position_at_a_time() -> None:
    path = _path([(100, 100.4, 99.6, 100.1)] * 30)
    sigs = [
        _sig(1, 99.0, 105.0, hold=10, at_minute=0),
        _sig(1, 99.0, 105.0, at_minute=5),
        _sig(1, 99.0, 105.0, hold=5, at_minute=15),
    ]
    trades = run_backtest(sigs, 1, path, NO_COST)
    assert trades.height == 2  # the minute-5 signal overlaps the first trade
    assert trades["exit_reason"].to_list() == ["time", "time"]
    assert trades["minutes_held"][0] == 10


def test_stop_on_wrong_side_of_fill_is_skipped_and_commission_reduces_r() -> None:
    path = _path([(100, 101, 99.5, 100.5), (100.5, 102.5, 100.4, 102.0)])
    # Long fills at 100.0 but the stop is 100.5 (above the fill): no valid risk -> skipped.
    assert run_backtest([_sig(1, stop=100.5, target=103)], 1, path, NO_COST).height == 0
    costs = CostModel(spread=0.0, stop_slippage_atr=0.0, commission_per_side=0.05)
    tr = run_backtest([_sig(1, stop=99.0, target=102.0)], 1, path, costs).row(0, named=True)
    assert tr["r_net"] == pytest.approx(tr["r_gross"] - 0.1 / 1.0)
    s = summarize(run_backtest([_sig(1, stop=99.0, target=102.0)], 1, path, costs))
    assert s["trades"] == 1 and s["win_rate"] == 1.0
