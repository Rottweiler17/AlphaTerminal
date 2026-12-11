"use client";

import { useCallback, useEffect, useState } from "react";
import PriceChart, { type Overlays } from "@/components/PriceChart";
import PreTradePanel from "@/components/PreTradePanel";
import { fetchJson, type FeatureRow, type InstrumentSpec, type OHLCVBar, type PreTradeReport } from "@/lib/api";

const TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"];
const OVERLAY_COLS = [
  "vwap", "bos_up", "bos_down", "choch_up", "choch_down", "pdh", "pdl", "asia_high", "asia_low",
  "london_high", "london_low", "sweep_pd_low", "sweep_pd_high", "sweep_asia_low", "sweep_asia_high",
  "sweep_london_low", "sweep_london_high",
].join(",");

export default function TerminalPage() {
  const [instruments, setInstruments] = useState<InstrumentSpec[]>([]);
  const [symbol, setSymbol] = useState("XAUUSD");
  const [tf, setTf] = useState("15m");
  const [bars, setBars] = useState<OHLCVBar[]>([]);
  const [features, setFeatures] = useState<FeatureRow[]>([]);
  const [hasFeatures, setHasFeatures] = useState(false);
  const [report, setReport] = useState<PreTradeReport | null>(null);
  const [evalAt, setEvalAt] = useState<string | null>(null);
  const [live, setLive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [risk, setRisk] = useState(0.5);
  const [equity, setEquity] = useState(10000);
  const [overlays, setOverlays] = useState<Overlays>({ structure: true, sessionSweeps: false, pdSweeps: true, levels: true });

  useEffect(() => {
    fetchJson<InstrumentSpec[]>("/instruments").then(setInstruments).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    setReport(null);
    setEvalAt(null);
    fetchJson<OHLCVBar[]>(`/market-data/ohlcv?symbol=${symbol}&timeframe=${tf}&limit=400`)
      .then(setBars)
      .catch((e) => setError(String(e)));
    fetchJson<FeatureRow[]>(`/features/${symbol}/${tf}?limit=400&columns=${OVERLAY_COLS}`)
      .then((f) => {
        setFeatures(f);
        setHasFeatures(true);
      })
      .catch(() => {
        setFeatures([]);
        setHasFeatures(false);
      });
  }, [symbol, tf]);

  const runEval = useCallback(
    async (atUtc: string | null) => {
      if (!hasFeatures) return;
      setLoading(true);
      setError(null);
      try {
        const body = {
          symbol,
          timeframe: tf,
          at_utc: live ? null : atUtc,
          account_equity: equity,
          max_risk_pct: risk,
        };
        setReport(await fetchJson<PreTradeReport>("/pretrade/evaluate", { method: "POST", body: JSON.stringify(body) }));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [symbol, tf, live, equity, risk, hasFeatures]
  );

  // Default evaluation: replay at the latest bar (data is historical), or live if toggled.
  useEffect(() => {
    if (!hasFeatures || bars.length === 0) return;
    runEval(evalAt ?? bars[bars.length - 1].timestamp_utc);
  }, [hasFeatures, bars, evalAt, runEval]);

  return (
    <main className="grid grid-cols-1 xl:grid-cols-12 gap-4 p-4">
      <aside className="xl:col-span-2 rounded-xl border border-terminal-border bg-terminal-panel p-3 space-y-1.5 h-fit">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">Markets</h2>
        {instruments.map((i) => (
          <button
            key={i.symbol}
            onClick={() => setSymbol(i.symbol)}
            className={`w-full text-left rounded-md border px-2.5 py-2 text-xs ${
              i.symbol === symbol ? "border-blue-500/60 bg-blue-500/10" : "border-terminal-border hover:border-slate-600"
            }`}
          >
            <div className="font-semibold text-white">{i.symbol}</div>
            <div className="text-slate-500 truncate">{i.display_name}</div>
          </button>
        ))}
      </aside>

      <section className="xl:col-span-7 space-y-3">
        <div className="rounded-xl border border-terminal-border bg-terminal-panel p-3">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div>
              <h1 className="text-sm font-semibold text-white">
                {symbol} · {tf}
              </h1>
              <p className="text-[11px] text-slate-500">
                {bars.length} bars · {hasFeatures ? "feature overlays on (VWAP, levels, BOS/CHoCH, sweeps)" : "no feature set for this timeframe: build it to enable the gate"}
                {" · "}click a bar to replay the gate as of that bar
              </p>
            </div>
            <div className="flex items-center gap-1">
              {TIMEFRAMES.map((t) => (
                <button
                  key={t}
                  onClick={() => setTf(t)}
                  className={`px-2.5 py-1 rounded text-xs ${tf === t ? "bg-blue-600 text-white" : "border border-terminal-border text-slate-400 hover:text-white"}`}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
          <div className="flex flex-wrap gap-3 mb-2 text-[11px] text-slate-400">
            {([
              ["structure", "BOS / CHoCH"],
              ["pdSweeps", "PDH/PDL sweeps"],
              ["sessionSweeps", "Session sweeps"],
              ["levels", "Levels"],
            ] as [keyof Overlays, string][]).map(([k, label]) => (
              <label key={k} className="flex items-center gap-1">
                <input type="checkbox" checked={overlays[k]} onChange={(e) => setOverlays({ ...overlays, [k]: e.target.checked })} />
                {label}
              </label>
            ))}
          </div>
          <PriceChart bars={bars} features={features} report={report} overlays={overlays} onBarClick={(iso) => setEvalAt(iso)} />
        </div>
        <div className="rounded-xl border border-terminal-border bg-terminal-panel p-3 flex flex-wrap items-center gap-4 text-xs">
          <label className="flex items-center gap-2 text-slate-300">
            <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
            Live mode (freshness enforced)
          </label>
          <label className="flex items-center gap-2 text-slate-400">
            Equity
            <input type="number" value={equity} min={100} onChange={(e) => setEquity(Number(e.target.value))} className="w-24 rounded bg-terminal-bg border border-terminal-border px-2 py-1 text-slate-100" />
          </label>
          <label className="flex items-center gap-2 text-slate-400">
            Max risk %
            <input type="number" value={risk} step={0.1} min={0.1} max={2} onChange={(e) => setRisk(Number(e.target.value))} className="w-16 rounded bg-terminal-bg border border-terminal-border px-2 py-1 text-slate-100" />
          </label>
          <button onClick={() => runEval(evalAt ?? bars[bars.length - 1]?.timestamp_utc ?? null)} className="rounded bg-blue-600 px-3 py-1.5 font-medium text-white hover:bg-blue-500">
            Re-evaluate
          </button>
          <span className="text-slate-500">Execution: paper only. No order routing in this build.</span>
        </div>
      </section>

      <aside className="xl:col-span-3 rounded-xl border border-terminal-border bg-terminal-panel p-3 h-fit">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-3">Pre-trade decision gate</h2>
        <PreTradePanel report={report} loading={loading} error={error} />
      </aside>
    </main>
  );
}
