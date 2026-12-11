"""Rule-based candidate generators built on the causal feature matrix.

Each strategy maps features -> signals known at a bar's close; the backtester enters at the
next bar's open. Strategies only read columns computed from data <= the signal bar.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import polars as pl

from backend.app.backtest.engine import Signal

SignalFn = Callable[[pl.DataFrame, dict], list[Signal]]


def _any_recent(cols: list[str], k: int) -> pl.Expr:
    present = pl.any_horizontal([pl.col(c) for c in cols])
    return present.cast(pl.Int8).rolling_max(window_size=k).fill_null(0).cast(pl.Boolean)


def _to_signals(df: pl.DataFrame, setup: str, max_hold: int) -> list[Signal]:
    rows = df.select("timestamp_utc", "side", "stop", "target", "atr").iter_rows()
    return [
        Signal(
            timestamp_utc=t,
            side=int(s),
            stop=float(st),
            target=float(tg),
            max_hold_minutes=max_hold,
            setup=setup,
            atr=float(a),
        )
        for t, s, st, tg, a in rows
    ]


def _bracket(side: int, stop: pl.Expr, rr: float, min_risk_atr: float, max_risk_atr: float):
    risk = (pl.col("close") - stop) * side
    target = pl.col("close") + side * rr * risk
    ok = (risk >= min_risk_atr * pl.col("atr")) & (risk <= max_risk_atr * pl.col("atr"))
    return stop, target, ok


def sweep_fvg_reversal(df: pl.DataFrame, p: dict) -> list[Signal]:
    """Liquidity sweep of a session/PD level, then a displacement FVG back the other way."""
    k, rr = p["lookback"], p["rr"]
    sweep_lo = [c for c in ("sweep_asia_low", "sweep_london_low", "sweep_pd_low") if c in df]
    sweep_hi = [c for c in ("sweep_asia_high", "sweep_london_high", "sweep_pd_high") if c in df]
    gate = pl.col("data_ok")
    if p["killzone_only"] and "in_london" in df:
        gate = gate & (pl.col("in_london") | pl.col("in_ny_am"))
    if p.get("htf_filter") and "4h_trend" in df:
        gate_long, gate_short = gate & (pl.col("4h_trend") == 1), gate & (pl.col("4h_trend") == -1)
    else:
        gate_long = gate_short = gate
    buf = p["stop_buffer_atr"] * pl.col("atr")
    l_stop, l_tgt, l_ok = _bracket(
        1, pl.col("low").rolling_min(window_size=k + 2) - buf, rr, 0.3, 3.0
    )
    s_stop, s_tgt, s_ok = _bracket(
        -1, pl.col("high").rolling_max(window_size=k + 2) + buf, rr, 0.3, 3.0
    )
    longs = df.with_columns(side=pl.lit(1), stop=l_stop, target=l_tgt).filter(
        gate_long & _any_recent(sweep_lo, k) & pl.col("fvg_new_bull") & l_ok
    )
    shorts = df.with_columns(side=pl.lit(-1), stop=s_stop, target=s_tgt).filter(
        gate_short & _any_recent(sweep_hi, k) & pl.col("fvg_new_bear") & s_ok
    )
    return _to_signals(pl.concat([longs, shorts]), "sweep_fvg", p["max_hold_minutes"])


def vwap_reversion(df: pl.DataFrame, p: dict) -> list[Signal]:
    """Range regime: close re-enters the VWAP band from beyond -/+ z; target VWAP."""
    z = p["z"]
    regime = (pl.col("hurst") < p["max_hurst"]) & (pl.col("efficiency_ratio") < p["max_er"])
    gate = pl.col("data_ok") & regime & pl.col("vwap").is_not_null()
    buf = p["stop_buffer_atr"] * pl.col("atr")
    l_stop = pl.col("low").rolling_min(window_size=3) - buf
    s_stop = pl.col("high").rolling_max(window_size=3) + buf
    l_risk = pl.col("close") - l_stop
    s_risk = s_stop - pl.col("close")
    longs = df.with_columns(side=pl.lit(1), stop=l_stop, target=pl.col("vwap")).filter(
        gate
        & (pl.col("vwap_z").shift(1) < -z)
        & (pl.col("vwap_z") >= -z)
        & ((pl.col("vwap") - pl.col("close")) >= p["min_rr"] * l_risk)
        & (l_risk <= 3 * pl.col("atr"))
    )
    shorts = df.with_columns(side=pl.lit(-1), stop=s_stop, target=pl.col("vwap")).filter(
        gate
        & (pl.col("vwap_z").shift(1) > z)
        & (pl.col("vwap_z") <= z)
        & ((pl.col("close") - pl.col("vwap")) >= p["min_rr"] * s_risk)
        & (s_risk <= 3 * pl.col("atr"))
    )
    return _to_signals(pl.concat([longs, shorts]), "vwap_reversion", p["max_hold_minutes"])


def session_breakout(df: pl.DataFrame, p: dict) -> list[Signal]:
    """Break of the completed reference session range in the HTF trend direction
    (London range during NY AM for NY-calendar markets; 15-min opening range on NSE)."""
    if "london_high" in df:
        hi, lo, window, trend = "london_high", "london_low", "in_ny_am", "4h_trend"
    else:
        hi, lo, window, trend = "orb15_high", "orb15_low", "in_morning", "1h_trend"
    rr = p["rr"]
    mid = (pl.col(hi) + pl.col(lo)) / 2
    trend_col = pl.col(trend) if trend in df else pl.lit(0)
    gate = pl.col("data_ok") & pl.col(window)
    l_stop, l_tgt, l_ok = _bracket(1, mid, rr, 0.3, 3.0)
    s_stop, s_tgt, s_ok = _bracket(-1, mid, rr, 0.3, 3.0)
    cross_up = (pl.col("close") > pl.col(hi)) & (pl.col("close").shift(1) <= pl.col(hi).shift(1))
    cross_dn = (pl.col("close") < pl.col(lo)) & (pl.col("close").shift(1) >= pl.col(lo).shift(1))
    longs = df.with_columns(side=pl.lit(1), stop=l_stop, target=l_tgt).filter(
        gate & cross_up & (trend_col == 1) & l_ok
    )
    shorts = df.with_columns(side=pl.lit(-1), stop=s_stop, target=s_tgt).filter(
        gate & cross_dn & (trend_col == -1) & s_ok
    )
    return _to_signals(pl.concat([longs, shorts]), "session_breakout", p["max_hold_minutes"])


def smt_sweep_reversal(df: pl.DataFrame, p: dict) -> list[Signal]:
    """PDH/PDL sweep confirmed by SMT divergence against the correlated reference."""
    bull = [c for c in df.columns if c.startswith("smt_bull_")]
    bear = [c for c in df.columns if c.startswith("smt_bear_")]
    if not bull:
        return []
    k, rr = p["lookback"], p["rr"]
    buf = p["stop_buffer_atr"] * pl.col("atr")
    l_stop, l_tgt, l_ok = _bracket(1, pl.col("low").rolling_min(window_size=k) - buf, rr, 0.3, 3.0)
    s_stop, s_tgt, s_ok = _bracket(
        -1, pl.col("high").rolling_max(window_size=k) + buf, rr, 0.3, 3.0
    )
    longs = df.with_columns(side=pl.lit(1), stop=l_stop, target=l_tgt).filter(
        pl.col("data_ok")
        & _any_recent(["sweep_pd_low"], k)
        & _any_recent(bull, k)
        & (pl.col("close") > pl.col("pdl"))
        & l_ok
    )
    shorts = df.with_columns(side=pl.lit(-1), stop=s_stop, target=s_tgt).filter(
        pl.col("data_ok")
        & _any_recent(["sweep_pd_high"], k)
        & _any_recent(bear, k)
        & (pl.col("close") < pl.col("pdh"))
        & s_ok
    )
    return _to_signals(pl.concat([longs, shorts]), "smt_sweep", p["max_hold_minutes"])


@dataclass(frozen=True)
class StrategyDef:
    name: str
    fn: SignalFn
    params: dict = field(default_factory=dict)
    description: str = ""


STRATEGIES: dict[str, StrategyDef] = {
    s.name: s
    for s in [
        StrategyDef(
            "sweep_fvg",
            sweep_fvg_reversal,
            {
                "lookback": 6,
                "rr": 2.0,
                "stop_buffer_atr": 0.1,
                "killzone_only": True,
                "htf_filter": False,
                "max_hold_minutes": 480,
            },
            "Session/PD liquidity sweep then opposite displacement FVG, in kill zones",
        ),
        StrategyDef(
            "sweep_fvg_htf",
            sweep_fvg_reversal,
            {
                "lookback": 6,
                "rr": 2.0,
                "stop_buffer_atr": 0.1,
                "killzone_only": True,
                "htf_filter": True,
                "max_hold_minutes": 480,
            },
            "sweep_fvg aligned with the H4 trend",
        ),
        StrategyDef(
            "vwap_reversion",
            vwap_reversion,
            {
                "z": 2.0,
                "max_hurst": 0.45,
                "max_er": 0.3,
                "stop_buffer_atr": 0.3,
                "min_rr": 1.0,
                "max_hold_minutes": 240,
            },
            "Range-regime re-entry into the session VWAP 2-sigma band, target VWAP",
        ),
        StrategyDef(
            "session_breakout",
            session_breakout,
            {"rr": 2.0, "max_hold_minutes": 360},
            "London-range (or NSE opening-range) breakout in the HTF trend direction",
        ),
        StrategyDef(
            "smt_sweep",
            smt_sweep_reversal,
            {"lookback": 3, "rr": 2.0, "stop_buffer_atr": 0.2, "max_hold_minutes": 480},
            "PDH/PDL sweep with SMT divergence vs the correlated pair",
        ),
    ]
}
