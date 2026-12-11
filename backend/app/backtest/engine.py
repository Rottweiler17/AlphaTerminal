"""Event-driven trade simulator with bid/ask, slippage, commission and M1 path resolution.

Price conventions: OHLC bars are **bid** prices (MT5 charts). The ask is bid + spread.
* Long:  enters at ask, exits at bid. Stop/target trigger on bid.
* Short: enters at bid, exits at ask. Stop/target trigger on ask (bid + spread).
Within one path bar, if both stop and target are touched the stop is assumed first.
A stop gapped through fills at the bar open (worse than the stop), plus stop slippage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from backend.app.domain.instruments import InstrumentSpec


@dataclass(frozen=True)
class CostModel:
    spread: float  # price units
    slippage: float = 0.0  # price units on every market fill
    stop_slippage_atr: float = 0.05  # extra slippage on stop exits, as a fraction of ATR
    commission_per_side: float = 0.0  # price units per unit of the instrument

    @classmethod
    def for_instrument(
        cls, spec: InstrumentSpec, spread_mult: float = 1.0, slippage_ticks: float = 1.0
    ) -> CostModel:
        return cls(
            spread=spec.typical_spread_ticks * spec.tick_size * spread_mult,
            slippage=slippage_ticks * spec.tick_size,
            # Spec commission is per lot round turn (industry convention), in quote currency.
            commission_per_side=spec.commission_per_lot / 2 / spec.contract_multiplier
            if spec.contract_multiplier
            else 0.0,
        )


@dataclass
class Signal:
    timestamp_utc: object  # bar at whose close the signal is known
    side: int  # +1 long, -1 short
    stop: float
    target: float
    max_hold_minutes: int
    setup: str
    atr: float = float("nan")
    extras: dict = field(default_factory=dict)


TRADE_SCHEMA = {
    "setup": pl.Utf8,
    "side": pl.Int8,
    "signal_utc": pl.Datetime("us", "UTC"),
    "entry_utc": pl.Datetime("us", "UTC"),
    "exit_utc": pl.Datetime("us", "UTC"),
    "entry": pl.Float64,
    "exit": pl.Float64,
    "stop": pl.Float64,
    "target": pl.Float64,
    "risk": pl.Float64,
    "r_gross": pl.Float64,
    "r_net": pl.Float64,
    "cost_r": pl.Float64,
    "mfe_r": pl.Float64,
    "mae_r": pl.Float64,
    "minutes_held": pl.Int64,
    "exit_reason": pl.Utf8,
}


class PathData:
    """Price path used to resolve fills (M1 bars when available)."""

    def __init__(self, bars: pl.DataFrame) -> None:
        b = bars.sort("timestamp_utc")
        self.ts = b["timestamp_utc"].dt.epoch("us").to_numpy()
        self.open = b["open"].to_numpy()
        self.high = b["high"].to_numpy()
        self.low = b["low"].to_numpy()
        self.close = b["close"].to_numpy()
        self.step_us = int(np.median(np.diff(self.ts))) if len(self.ts) > 1 else 60_000_000


def _simulate_one(sig: Signal, entry_us: int, path: PathData, costs: CostModel) -> dict | None:
    i0 = int(np.searchsorted(path.ts, entry_us, side="left"))
    if i0 >= len(path.ts):
        return None
    end_us = path.ts[i0] + sig.max_hold_minutes * 60_000_000
    i1 = int(np.searchsorted(path.ts, end_us, side="left"))
    i1 = max(i1, i0 + 1)
    o, h, lo, c = path.open[i0:i1], path.high[i0:i1], path.low[i0:i1], path.close[i0:i1]
    spread, slip, side = costs.spread, costs.slippage, sig.side
    stop_slip = costs.stop_slippage_atr * (sig.atr if np.isfinite(sig.atr) else 0.0)

    if side == 1:
        entry = o[0] + spread + slip
        trig_hi, trig_lo, trig_open = h, lo, o  # exits on bid
    else:
        entry = o[0] - slip
        trig_hi, trig_lo, trig_open = h + spread, lo + spread, o + spread  # exits on ask
    risk = (entry - sig.stop) * side
    if risk <= 0 or not np.isfinite(risk):
        return None  # stop on the wrong side of the actual fill: skip the trade

    if side == 1:
        stop_hit = trig_lo <= sig.stop
        tp_hit = trig_hi >= sig.target
    else:
        stop_hit = trig_hi >= sig.stop
        tp_hit = trig_lo <= sig.target
    first_stop = int(np.argmax(stop_hit)) if stop_hit.any() else None
    first_tp = int(np.argmax(tp_hit)) if tp_hit.any() else None

    if first_stop is not None and (first_tp is None or first_stop <= first_tp):
        k = first_stop
        gapped = (trig_open[k] - sig.stop) * side < 0  # opened beyond the stop
        raw = trig_open[k] if gapped else sig.stop
        exit_px = raw - side * (slip + stop_slip)
        reason = "stop_gap" if gapped else "stop"
    elif first_tp is not None:
        k = first_tp
        gapped = (trig_open[k] - sig.target) * side > 0  # opened beyond target: better fill
        exit_px = trig_open[k] if gapped else sig.target
        reason = "target"
    else:
        k = len(c) - 1
        exit_px = (c[k] if side == 1 else c[k] + spread) - side * slip
        reason = "time"

    fav = (trig_hi[: k + 1].max() - entry) if side == 1 else (entry - trig_lo[: k + 1].min())
    adv = (entry - trig_lo[: k + 1].min()) if side == 1 else (trig_hi[: k + 1].max() - entry)
    commission = 2 * costs.commission_per_side
    r_gross = (exit_px - entry) * side / risk
    r_net = r_gross - commission / risk
    # Round-trip friction in R: spread is paid once (entry for longs, exit for shorts).
    cost_r = (spread + 2 * slip + commission) / risk
    return {
        "setup": sig.setup,
        "side": side,
        "signal_utc": sig.timestamp_utc,
        "entry_utc": int(path.ts[i0]),
        "exit_utc": int(path.ts[i0 + k] + path.step_us),
        "entry": float(entry),
        "exit": float(exit_px),
        "stop": float(sig.stop),
        "target": float(sig.target),
        "risk": float(risk),
        "r_gross": float(r_gross),
        "r_net": float(r_net),
        "cost_r": float(cost_r),
        "mfe_r": float(max(fav, 0.0) / risk),
        "mae_r": float(max(adv, 0.0) / risk),
        "minutes_held": int((path.ts[i0 + k] + path.step_us - path.ts[i0]) // 60_000_000),
        "exit_reason": reason,
    }


def run_backtest(
    signals: list[Signal],
    signal_bar_minutes: int,
    path: PathData,
    costs: CostModel,
    one_position: bool = True,
) -> pl.DataFrame:
    """Simulate signals in time order. Entry = open of the bar after the signal bar."""
    trades: list[dict] = []
    busy_until = -1
    ordered = sorted(signals, key=lambda s: s.timestamp_utc)
    if not ordered:
        return pl.DataFrame(schema=TRADE_SCHEMA)
    sig_us = (
        pl.Series([s.timestamp_utc for s in ordered]).cast(pl.Datetime("us", "UTC")).dt.epoch("us")
    ).to_numpy()
    bar_us = signal_bar_minutes * 60_000_000
    for sig, t_us in zip(ordered, sig_us, strict=True):
        entry_us = int(t_us) + bar_us
        if one_position and entry_us < busy_until:
            continue
        trade = _simulate_one(sig, entry_us, path, costs)
        if trade is None:
            continue
        trades.append(trade)
        busy_until = trade["exit_utc"]
    if not trades:
        return pl.DataFrame(schema=TRADE_SCHEMA)
    df = pl.DataFrame(trades)
    return df.with_columns(
        pl.from_epoch("entry_utc", time_unit="us").dt.replace_time_zone("UTC"),
        pl.from_epoch("exit_utc", time_unit="us").dt.replace_time_zone("UTC"),
        pl.col("signal_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("side").cast(pl.Int8),
    ).select(list(TRADE_SCHEMA))
