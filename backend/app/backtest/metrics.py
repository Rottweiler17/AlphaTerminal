"""Trade-list performance metrics (all in R units unless stated)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl


def _max_drawdown(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    return float((peak - equity).max())


def summarize(trades: pl.DataFrame, r_col: str = "r_net") -> dict:
    n = trades.height
    if n == 0:
        return {"trades": 0}
    r = trades[r_col].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    gross_loss = -losses.sum()
    daily = (
        trades.group_by(pl.col("exit_utc").dt.date().alias("d"))
        .agg(pl.col(r_col).sum().alias("r"))
        .sort("d")
    )
    span_days = max((trades["exit_utc"].max() - trades["entry_utc"].min()).days, 1)
    daily_r = daily["r"].to_numpy()
    # Annualise over calendar trading days in the span (days without trades count as 0R).
    n_days = span_days * 252 / 365
    mean_d = daily_r.sum() / n_days
    var_d = (np.sum(daily_r**2) / n_days) - mean_d**2
    sharpe = mean_d / math.sqrt(var_d) * math.sqrt(252) if var_d > 0 else float("nan")
    return {
        "trades": n,
        "win_rate": round(float((r > 0).mean()), 4),
        "expectancy_r": round(float(r.mean()), 4),
        "gross_expectancy_r": round(float(trades["r_gross"].mean()), 4),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "profit_factor": round(float(wins.sum() / gross_loss), 3) if gross_loss > 0 else None,
        "total_r": round(float(r.sum()), 2),
        "max_drawdown_r": round(_max_drawdown(r), 2),
        "sharpe_daily_ann": round(sharpe, 3) if math.isfinite(sharpe) else None,
        "trades_per_year": round(n / (span_days / 365.25), 1),
        "avg_cost_r": round(float(trades["cost_r"].mean()), 4),
        "avg_mfe_r": round(float(trades["mfe_r"].mean()), 3),
        "avg_mae_r": round(float(trades["mae_r"].mean()), 3),
        "median_minutes_held": int(trades["minutes_held"].median()),
        "exit_reasons": dict(trades.group_by("exit_reason").len().sort("exit_reason").iter_rows()),
    }


def breakdown(trades: pl.DataFrame, by: pl.Expr, r_col: str = "r_net") -> pl.DataFrame:
    """Per-group stability table (e.g. by year or setup)."""
    return (
        trades.group_by(by)
        .agg(
            pl.len().alias("trades"),
            (pl.col(r_col) > 0).mean().round(3).alias("win_rate"),
            pl.col(r_col).mean().round(3).alias("expectancy_r"),
            pl.col(r_col).sum().round(1).alias("total_r"),
        )
        .sort(by.meta.output_name())
    )
