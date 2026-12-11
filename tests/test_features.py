"""Phase 1 feature engines: zero-lookahead proof (prefix invariance) and engine semantics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from backend.app.domain.instruments import get_instrument
from backend.app.domain.market_data import Timeframe
from backend.app.domain.sessions import resample_ohlcv
from backend.app.features.common import join_higher_timeframe
from backend.app.features.cross_asset import cross_asset_features
from backend.app.features.liquidity import liquidity_features
from backend.app.features.pipeline import compute_bar_features
from backend.app.features.regime import regime_features
from backend.app.features.structure import structure_features

XAU = get_instrument("XAUUSD")
NIFTY = get_instrument("NIFTY")


def _random_walk(start: datetime, n: int, step_min: int, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ts, t = [], start
    while len(ts) < n:
        if t.weekday() < 5:  # weekdays only
            ts.append(t)
        t += timedelta(minutes=step_min)
    close = 2000 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.0006, n)) * close
    return pl.DataFrame(
        {
            "symbol": "XAUUSD",
            "timeframe": f"{step_min}m",
            "timestamp_utc": ts,
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": rng.integers(10, 500, n).astype(float),
            "source": "synthetic",
        }
    ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))


@pytest.mark.parametrize("cut_fraction", [0.35, 0.6, 0.87])
def test_bar_features_are_prefix_invariant(cut_fraction: float) -> None:
    """Features at bar t must not change when bars after t are removed (no lookahead)."""
    bars = _random_walk(datetime(2024, 1, 8, 0, 0, tzinfo=UTC), 6000, 5)
    full = compute_bar_features(bars, Timeframe.M5, XAU.calendar)
    cut = int(bars.height * cut_fraction)
    partial = compute_bar_features(bars.head(cut), Timeframe.M5, XAU.calendar)
    assert_frame_equal(full.head(cut), partial, check_exact=False, rel_tol=1e-9, abs_tol=1e-9)


def test_nse_features_are_prefix_invariant() -> None:
    bars = _random_walk(datetime(2024, 1, 8, 3, 45, tzinfo=UTC), 3000, 15, seed=3)
    # keep NSE hours only (09:15-15:30 IST = 03:45-10:00 UTC)
    bars = bars.filter(
        (pl.col("timestamp_utc").dt.hour() * 60 + pl.col("timestamp_utc").dt.minute()).is_between(
            225, 585
        )
    )
    full = compute_bar_features(bars, Timeframe.M15, NIFTY.calendar)
    cut = bars.height // 2
    partial = compute_bar_features(bars.head(cut), Timeframe.M15, NIFTY.calendar)
    assert_frame_equal(full.head(cut), partial, check_exact=False, rel_tol=1e-9, abs_tol=1e-9)


def test_swing_confirmed_only_after_n_bars_and_bos_choch() -> None:
    highs = [10, 11, 12, 15, 12, 11, 10, 9, 8, 9, 10, 16, 17, 12, 11, 10, 5, 4]
    t0 = datetime(2024, 1, 8, tzinfo=UTC)
    df = pl.DataFrame(
        {
            "timestamp_utc": [t0 + timedelta(minutes=5 * i) for i in range(len(highs))],
            "open": [h - 0.5 for h in highs],
            "high": [float(h) for h in highs],
            "low": [h - 1.0 for h in highs],
            "close": [h - 0.2 for h in highs],
        }
    ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")), atr=pl.lit(1.0))
    out = structure_features(df, swing_n=3)
    sh = out["swing_high_confirmed"].to_list()
    assert sh.index(True) == 6  # pivot at bar 3 (high 15) confirmed at bar 3+3
    assert out["last_swing_high"][5] is None and out["last_swing_high"][6] == 15.0
    # close 15.8 at bar 11 breaks the 15 swing high -> bullish BOS (no prior trend)
    assert out["bos_up"][11] is True and out["trend"][11] == 1
    # bars 16/17 close below the confirmed swing low -> change of character down
    assert out["choch_down"].any()
    assert out["trend"][-1] == -1


def test_asian_range_published_only_after_session_end() -> None:
    # 5m bars across one NY session day (EST: Asia 20:00-24:00 NY = 01:00-05:00 UTC).
    bars = _random_walk(datetime(2024, 1, 9, 0, 0, tzinfo=UTC), 200, 5)
    out = liquidity_features(regime_features(bars), XAU.calendar, 5)
    ts = out["timestamp_utc"].to_list()
    asia_high = out["asia_high"].to_list()
    before = [
        h for t, h in zip(ts, asia_high, strict=True) if t < datetime(2024, 1, 9, 5, 0, tzinfo=UTC)
    ]
    after = out.filter(pl.col("timestamp_utc") == datetime(2024, 1, 9, 5, 0, tzinfo=UTC))
    assert all(h is None for h in before)
    in_asia = bars.filter(
        pl.col("timestamp_utc").is_between(
            datetime(2024, 1, 9, 1, 0, tzinfo=UTC),
            datetime(2024, 1, 9, 4, 55, tzinfo=UTC),
        )
    )
    assert after["asia_high"][0] == pytest.approx(in_asia["high"].max())


def test_htf_join_uses_completed_bars_only() -> None:
    m5 = _random_walk(datetime(2024, 1, 8, 0, 0, tzinfo=UTC), 300, 5)
    h1 = resample_ohlcv(
        m5.with_columns(pl.lit(None, dtype=pl.Float64).alias("spread")), Timeframe.H1, XAU.calendar
    )
    h1 = h1.with_columns(pl.col("close").alias("h1_close_marker"))
    out = join_higher_timeframe(
        m5, Timeframe.M5, h1, Timeframe.H1, ["h1_close_marker"], XAU.calendar, ""
    )
    row = out.filter(pl.col("timestamp_utc") == datetime(2024, 1, 8, 1, 55, tzinfo=UTC))
    # The 01:55 M5 bar closes at 02:00, exactly when the 01:00 H1 bar completes.
    h1_0100 = h1.filter(pl.col("timestamp_utc") == datetime(2024, 1, 8, 1, 0, tzinfo=UTC))
    assert row["h1_close_marker"][0] == h1_0100["close"][0]
    row = out.filter(pl.col("timestamp_utc") == datetime(2024, 1, 8, 1, 50, tzinfo=UTC))
    h1_0000 = h1.filter(pl.col("timestamp_utc") == datetime(2024, 1, 8, 0, 0, tzinfo=UTC))
    assert row["h1_close_marker"][0] == h1_0000["close"][0]


def test_hurst_separates_trending_from_mean_reverting() -> None:
    n = 3000
    rng = np.random.default_rng(1)
    t0 = datetime(2024, 1, 8, tzinfo=UTC)
    ts = [t0 + timedelta(minutes=5 * i) for i in range(n)]

    def frame(log_px: np.ndarray) -> pl.DataFrame:
        c = 100 * np.exp(log_px)
        return pl.DataFrame(
            {"timestamp_utc": ts, "open": c, "high": c * 1.0005, "low": c * 0.9995, "close": c}
        )

    noise = rng.normal(0, 0.001, n)
    rets = np.zeros(n)
    for i in range(1, n):
        rets[i] = 0.5 * rets[i - 1] + noise[i]  # persistent (positively autocorrelated) returns
    trending = np.cumsum(rets)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.3 * ar[i - 1] + noise[i]  # mean-reverting level
    h_trend = regime_features(frame(trending))["hurst"].drop_nulls().mean()
    h_mr = regime_features(frame(ar))["hurst"].drop_nulls().mean()
    assert h_trend > 0.55 > 0.45 > h_mr


def test_smt_divergence_flags_unconfirmed_high() -> None:
    t0 = datetime(2024, 1, 8, tzinfo=UTC)
    ts = [t0 + timedelta(minutes=5 * i) for i in range(30)]
    a_high = [10.0] * 29 + [12.0]  # A makes a new 20-bar high on the last bar
    b_high = [20.0] * 10 + [25.0] + [20.0] * 19  # B's high was earlier: no confirmation

    def frame(h: list[float]) -> pl.DataFrame:
        return pl.DataFrame(
            {"timestamp_utc": ts, "open": h, "high": h, "low": [x - 1 for x in h], "close": h}
        ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))

    out = cross_asset_features(frame(a_high), frame(b_high), "ref", smt_window=20)
    assert out["smt_bear_ref"][-1] is True
