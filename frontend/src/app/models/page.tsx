"use client";

import { useEffect, useState } from "react";
import { fetchJson, fmt, type ModelEntry } from "@/lib/api";

export default function ModelsPage() {
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetchJson<ModelEntry[]>("/models").then(setModels).catch((e) => setError(String(e)));
  }, []);

  return (
    <main className="p-4 space-y-4">
      <div>
        <h1 className="text-sm font-semibold text-white">Model Arena: meta-label models, purged walk-forward</h1>
        <p className="text-xs text-slate-400">
          Promotion gate: DSR ≥ 0.95, OOS AUC ≥ 0.55 and positive sequential OOS expectancy. Only validated models can produce an APPROVED pre-trade verdict.
        </p>
      </div>
      {error && <p className="text-xs text-red-300">{error}</p>}
      <div className="overflow-x-auto rounded-xl border border-terminal-border bg-terminal-panel">
        <table className="w-full text-xs">
          <thead className="text-slate-400 border-b border-terminal-border">
            <tr className="text-left">
              {["Model", "Status", "Candidates", "AUC LR / LGBM", "Brier (base)", "OOS base E", "Selected E (rejected)", "1-position trades / E / total", "DSR"].map((h) => (
                <th key={h} className="px-3 py-2 font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-terminal-border/60">
            {models.map((m) => (
              <tr key={m.name}>
                <td className="px-3 py-2 text-white font-medium">{m.symbol} {m.timeframe}</td>
                <td className="px-3 py-2">
                  <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${m.validated ? "bg-emerald-500/15 text-emerald-300" : "bg-slate-700/50 text-slate-300"}`}>
                    {m.validated ? "VALIDATED" : "RESEARCH ONLY"}
                  </span>
                </td>
                <td className="px-3 py-2 tabular-nums">{m.candidates?.toLocaleString()}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(m.logreg?.auc, 3)} / {fmt.num(m.lgbm?.auc, 3)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(m.lgbm?.brier, 4)} ({fmt.num(m.lgbm?.brier_base_rate, 4)})</td>
                <td className="px-3 py-2 tabular-nums">{fmt.r(m.lgbm?.base_expectancy_r)}</td>
                <td className="px-3 py-2 tabular-nums">{fmt.r(m.lgbm?.taken_expectancy_r)} ({fmt.r(m.lgbm?.rejected_expectancy_r)})</td>
                <td className="px-3 py-2 tabular-nums">{m.lgbm?.sequential_trades} / {fmt.r(m.lgbm?.sequential_expectancy_r)} / {fmt.num(m.lgbm?.sequential_total_r, 1)}R</td>
                <td className="px-3 py-2 tabular-nums">{fmt.num(m.lgbm?.dsr?.dsr, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-4">
        {models.map((m) => (
          <div key={m.name} className="rounded-xl border border-terminal-border bg-terminal-panel p-3 text-xs space-y-2">
            <h2 className="font-semibold text-white">{m.symbol} {m.timeframe}</h2>
            <div>
              <p className="text-slate-400 mb-1">Calibration (OOS): predicted vs realised win rate</p>
              {m.lgbm?.calibration.map((c) => (
                <div key={c.p_mean} className="flex items-center gap-2">
                  <span className="w-12 tabular-nums text-slate-400">{fmt.pct(c.p_mean)}</span>
                  <div className="flex-1 h-1.5 bg-slate-800 rounded">
                    <div className="h-1.5 bg-blue-500 rounded" style={{ width: `${c.win_rate * 100}%` }} />
                  </div>
                  <span className="w-12 tabular-nums text-right">{fmt.pct(c.win_rate)}</span>
                </div>
              ))}
            </div>
            <div>
              <p className="text-slate-400 mb-1">Top drivers (mean |SHAP|)</p>
              <p className="text-slate-300">{m.shap_top?.slice(0, 8).map(([n, v]) => `${n} ${v}`).join(" · ")}</p>
            </div>
            <div>
              <p className="text-slate-400 mb-1">Walk-forward folds (test start · AUC · base E → selected E, n)</p>
              {m.folds?.map((f) => (
                <p key={f.test_start} className="tabular-nums text-slate-300">
                  {f.test_start} · {fmt.num(f.auc, 3)} · {fmt.r(f.base_e, 2)} → {fmt.r(f.taken_e, 2)}, {f.taken}
                </p>
              ))}
            </div>
          </div>
        ))}
      </div>
    </main>
  );
}
