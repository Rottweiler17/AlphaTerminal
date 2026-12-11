"use client";

import { useEffect, useState } from "react";
import { fetchJson, type DatasetSummary, type QaReport } from "@/lib/api";

export default function DataPage() {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [qa, setQa] = useState<QaReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetchJson<DatasetSummary[]>("/datasets").then(setDatasets).catch((e) => setError(String(e)));
  }, []);

  const openQa = (d: DatasetSummary) =>
    fetchJson<QaReport>(`/datasets/${d.symbol}/${d.timeframe}/qa`).then(setQa).catch((e) => setError(String(e)));

  return (
    <main className="grid grid-cols-1 xl:grid-cols-12 gap-4 p-4">
      <section className="xl:col-span-8 rounded-xl border border-terminal-border bg-terminal-panel overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-slate-400 border-b border-terminal-border">
            <tr className="text-left">
              {["Symbol", "TF", "Rows", "Start", "End", "Size", "Sources", ""].map((h) => (
                <th key={h} className="px-3 py-2 font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-terminal-border/60">
            {datasets.map((d) => (
              <tr key={`${d.symbol}-${d.timeframe}`}>
                <td className="px-3 py-1.5 text-white">{d.symbol}</td>
                <td className="px-3 py-1.5">{d.timeframe}</td>
                <td className="px-3 py-1.5 tabular-nums">{d.row_count.toLocaleString()}</td>
                <td className="px-3 py-1.5 text-slate-400">{d.start_utc?.slice(0, 10)}</td>
                <td className="px-3 py-1.5 text-slate-400">{d.end_utc?.slice(0, 10)}</td>
                <td className="px-3 py-1.5 tabular-nums">{d.total_size_mb} MB</td>
                <td className="px-3 py-1.5 text-slate-400">{d.sources.join(", ")}</td>
                <td className="px-3 py-1.5">
                  <button onClick={() => openQa(d)} className="text-blue-300 hover:text-blue-200">QA</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <aside className="xl:col-span-4 rounded-xl border border-terminal-border bg-terminal-panel p-3 text-xs h-fit space-y-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Data quality report</h2>
        {error && <p className="text-red-300">{error}</p>}
        {!qa && <p className="text-slate-500">Select a dataset&apos;s QA link.</p>}
        {qa && (
          <>
            <p className="text-white font-semibold">{qa.symbol} {qa.timeframe} · {qa.passed ? "structure OK" : "STRUCTURE FAILED"}</p>
            <p>Coverage {qa.coverage_pct}% · {qa.gap_count} gaps ({qa.missing_bars.toLocaleString()} missing bars) · {qa.spike_count} spikes</p>
            <ul className="list-disc pl-4 text-amber-200/80">{qa.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
            <p className="text-slate-400 pt-1">Largest gaps</p>
            {qa.largest_gaps.map((g) => (
              <p key={g.start_utc} className="tabular-nums text-slate-300">
                {g.start_utc.slice(0, 16)} → {g.end_utc.slice(0, 16)} · {g.missing_bars} bars
              </p>
            ))}
          </>
        )}
      </aside>
    </main>
  );
}
