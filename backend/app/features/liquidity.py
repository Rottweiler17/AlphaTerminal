"""Session liquidity: session ranges (published only after each session ends), previous
trading-day high/low, and liquidity sweeps of those levels.

Sweep of a high: the bar trades above the level but closes back below it (and vice versa).
"""

from __future__ import annotations

import polars as pl

from backend.app.domain.sessions import SessionCalendar, hhmm_to_minutes
from backend.app.features.common import safe_div, trading_date_expr

# name -> (timezone, session-day start, {session: (start, end)}) in local wall-clock time.
SESSION_SETS: dict[str, tuple[str, str, dict[str, tuple[str, str]]]] = {
    # ICT-style ranges in New York time; the session day starts 17:00 NY, so the Asian
    # range (20:00-24:00) precedes London and NY AM of the same session day.
    "NY": (
        "America/New_York",
        "17:00",
        {"asia": ("20:00", "24:00"), "london": ("02:00", "05:00"), "ny_am": ("07:00", "10:00")},
    ),
    "NSE": (
        "Asia/Kolkata",
        "16:00",
        {"orb15": ("09:15", "09:30"), "morning": ("09:15", "11:00")},
    ),
}


def session_set_for(calendar: SessionCalendar) -> str:
    return "NSE" if calendar.timezone == "Asia/Kolkata" else "NY"


def _sweep_high(level: str, name: str) -> pl.Expr:
    lvl = pl.col(level)
    return (
        ((pl.col("high") > lvl) & (pl.col("close") < lvl))
        .fill_null(False)
        .alias(f"sweep_{name}_high")
    )


def _sweep_low(level: str, name: str) -> pl.Expr:
    lvl = pl.col(level)
    return (
        ((pl.col("low") < lvl) & (pl.col("close") > lvl))
        .fill_null(False)
        .alias(f"sweep_{name}_low")
    )


def liquidity_features(
    df: pl.DataFrame, calendar: SessionCalendar, bar_minutes: int
) -> pl.DataFrame:
    """Requires ``atr``. Adds session ranges, PDH/PDL, sweeps and distances (ATR units)."""
    tz, day_start, sessions = SESSION_SETS[session_set_for(calendar)]
    offset = (1440 - hhmm_to_minutes(day_start)) % 1440
    shifted = pl.col("timestamp_utc").dt.convert_time_zone(tz).dt.replace_time_zone(
        None
    ) + pl.duration(minutes=offset)
    # Minutes since the session-day start; every session is then a plain [s, e) interval.
    out = df.with_columns(
        shifted.dt.date().alias("_sday"),
        (shifted.dt.hour().cast(pl.Int32) * 60 + shifted.dt.minute().cast(pl.Int32)).alias("_sm"),
    )

    sweeps: list[pl.Expr] = []
    for name, (start, end) in sessions.items():
        s = (hhmm_to_minutes(start) + offset) % 1440
        e = s + (hhmm_to_minutes(end) - hhmm_to_minutes(start))
        in_sess = (pl.col("_sm") >= s) & (pl.col("_sm") < e)
        grp = (
            out.filter(in_sess)
            .group_by("_sday")
            .agg(pl.col("high").max().alias("_h"), pl.col("low").min().alias("_l"))
        )
        # Publish the range only on bars that open at/after the session's end.
        ended = pl.col("_sm") >= e
        out = (
            out.join(grp, on="_sday", how="left")
            .with_columns(
                in_sess.alias(f"in_{name}"),
                pl.when(ended).then(pl.col("_h")).alias(f"{name}_high"),
                pl.when(ended).then(pl.col("_l")).alias(f"{name}_low"),
            )
            .drop("_h", "_l")
        )
        sweeps += [_sweep_high(f"{name}_high", name), _sweep_low(f"{name}_low", name)]

    out = out.with_columns(sweeps)

    # Previous trading day's high/low (instrument calendar), known for the whole next day.
    out = out.with_columns(trading_date_expr(calendar).alias("_tday"))
    daily = (
        out.group_by("_tday")
        .agg(pl.col("high").max().alias("pdh"), pl.col("low").min().alias("pdl"))
        .sort("_tday")
        .with_columns(pl.col("pdh").shift(1), pl.col("pdl").shift(1))
    )
    out = out.join(daily, on="_tday", how="left").with_columns(
        _sweep_high("pdh", "pd"),
        _sweep_low("pdl", "pd"),
        safe_div(pl.col("pdh") - pl.col("close"), pl.col("atr")).alias("dist_pdh_atr"),
        safe_div(pl.col("close") - pl.col("pdl"), pl.col("atr")).alias("dist_pdl_atr"),
    )
    _ = bar_minutes  # bars are labelled by open time; "ended" compares open time to end
    return out.drop([c for c in out.columns if c.startswith("_")]).sort("timestamp_utc")
