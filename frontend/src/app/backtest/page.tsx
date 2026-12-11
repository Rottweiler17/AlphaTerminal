"use client";

import { useEffect, useState } from "react";
import { fetchJson, fmt, type BacktestRow } from "@/lib/api";

export default function BacktestPage() {
  const [run, setRun] = useState<{ run: string; spread_mult: number; results: BacktestRow[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetchJson<{ run: string; spread_mult: number; results: BacktestRow[] }>("/backtests/latest").then(setRun).catch((e) => setError(String(e)));
  }, []);

  return (
    <main className="p-4 space-y-3">
      <div>
        <h1 className="text-sm font-semibold text-white">Backtest Lab: strategy zoo baseline</h1>
        <p className="text-xs text-slate-400">
          M1-path fills, bid/ask, stop-first ambiguity, stop slippage, round-turn commission. Default parameters, not optimised. Run{" "}
          <code className="text-slate-300">uv run python scripts/run_backtests.py</code> to refresh.
          {run && ` Latest run: ${run.run} (spread ×${run.spread_mult}).`}
        </p>
      </div>
      {error && <p className="text-xs text-red-300">{error}</p>}
      <div className="overflow-x-auto rounded-xl border border-terminal-border bg-terminal-panel">
        <table className="w-full text-xs">
          <thead className="text-slate-400 border-b border-terminal-border">
            <tr className="text-left">
              {["Market", "Strategy", "Trades", "Trades/yr", "Win", "Net E", "Zero-cost E", "Avg cost", "PF", "Max DD", "Sharpe"].map((h) => (
                <th key={h} className="px-3 py-2 font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-terminal-border/60">
            {run?.results.map((r) => (
              <tr key={`${r.symbol}-${r.tf}-${r.strategy}`}>
                <td className="px-3 py-2 text-white">{r.symbol} {r.tf}</td>
                <td className="px-3 py-2">{r.strategy}</td>
                <td className="px-3 py-2 tabular-nums">{r.trades}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(r.trades_per_year, 0)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.pct(r.win_rate)}</td>
                <td className={`px-3 py-2 tabular-nums ${(r.expectancy_r ?? 0) > 0 ? "text-emerald-300" : "text-red-300"}`}>{fmt.r(r.expectancy_r)}</td>
                <td className={`px-3 py-2 tabular-nums ${(r.frictionless_expectancy_r ?? 0) > 0 ? "text-emerald-300/80" : "text-slate-400"}`}>{fmt.r(r.frictionless_expectancy_r)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.r(r.avg_cost_r)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(r.profit_factor)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(r.max_drawdown_r, 1)}R</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(r.sharpe_daily_ann)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
