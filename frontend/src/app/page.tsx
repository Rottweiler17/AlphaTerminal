"use client";

import { useEffect, useRef, useState } from "react";
import { createChart, ColorType } from "lightweight-charts";
import {
  Activity,
  Database,
  ShieldCheck,
  TrendingUp,
  Layers,
  AlertTriangle,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8010/api/v1";

interface InstrumentSpec {
  symbol: string;
  display_name: string;
  region: string;
  exchange: string;
  quote_currency: string;
  supports_option_chain: boolean;
  tags: string[];
}

interface DatasetSummary {
  symbol: string;
  timeframe: string;
  row_count: number;
  start_utc: string | null;
  end_utc: string | null;
  parquet_files: number;
  total_size_mb: number;
  sources: string[];
}

interface OHLCVBar {
  timestamp_utc: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

interface ReadinessState {
  status: string;
  execution_mode: string;
  timescaledb: { ok: boolean; detail: string };
}

export default function AlphaTerminalPage() {
  const [readiness, setReadiness] = useState<ReadinessState | null>(null);
  const [instruments, setInstruments] = useState<InstrumentSpec[]>([]);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("XAUUSD");
  const [selectedTimeframe, setSelectedTimeframe] = useState<string>("15m");
  const [bars, setBars] = useState<OHLCVBar[]>([]);
  const [error, setError] = useState<string | null>(null);

  const chartContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    async function loadMeta() {
      try {
        const [rHealth, rInst, rData] = await Promise.all([
          fetch(`${API_BASE}/health/ready`),
          fetch(`${API_BASE}/instruments`),
          fetch(`${API_BASE}/datasets`),
        ]);
        if (rHealth.ok) setReadiness(await rHealth.json());
        if (rInst.ok) setInstruments(await rInst.json());
        if (rData.ok) setDatasets(await rData.json());
      } catch (err) {
        setError(err instanceof Error ? err.message : "Backend API unreachable");
      }
    }
    loadMeta();
  }, []);

  useEffect(() => {
    async function loadBars() {
      try {
        const res = await fetch(
          `${API_BASE}/market-data/ohlcv?symbol=${selectedSymbol}&timeframe=${selectedTimeframe}&limit=300`
        );
        if (res.ok) {
          setBars(await res.json());
          setError(null);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load market bars");
      }
    }
    loadBars();
  }, [selectedSymbol, selectedTimeframe]);

  useEffect(() => {
    if (!chartContainerRef.current) return;
    const container = chartContainerRef.current;

    const chart = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: "#0f141e" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "#1a2232" },
        horzLines: { color: "#1a2232" },
      },
      width: container.clientWidth,
      height: 400,
      timeScale: { timeVisible: true, secondsVisible: false },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    if (bars.length > 0) {
      candleSeries.setData(
        bars.map((b) => ({
          time: Math.floor(new Date(b.timestamp_utc).getTime() / 1000) as never,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close,
        }))
      );
      chart.timeScale().fitContent();
    }

    const handleResize = () => {
      if (chartContainerRef.current) {
        chart.applyOptions({ width: chartContainerRef.current.clientWidth });
      }
    };
    window.addEventListener("resize", handleResize);
    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
    };
  }, [bars]);

  const activeInst = instruments.find((i) => i.symbol === selectedSymbol);
  const symbolDatasets = datasets.filter((d) => d.symbol === selectedSymbol);

  return (
    <div className="min-h-screen bg-[#090c12] text-slate-200">
      {/* Top Institutional Status Bar */}
      <header className="border-b border-[#1d2636] bg-[#0f141e] px-5 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center">
            <Activity className="h-4 w-4 text-blue-400" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-wide uppercase text-white">
              AlphaTerminal <span className="text-blue-400">v0.1</span>
            </h1>
            <p className="text-xs text-slate-400">
              Multi-Angle Pre-Trade Intelligence & Simulation Cockpit
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            {readiness?.execution_mode ?? "PAPER_ONLY"}
          </span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 ${
              readiness?.timescaledb?.ok
                ? "border-blue-500/30 bg-blue-500/10 text-blue-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            {readiness?.timescaledb?.detail ?? "Connecting API..."}
          </span>
        </div>
      </header>

      {error && (
        <div className="mx-5 mt-4 flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>Backend API notice: {error}</span>
        </div>
      )}

      {/* Main 3-Column Cockpit */}
      <main className="grid grid-cols-1 lg:grid-cols-12 gap-4 p-5">
        {/* Left: Multi-Asset Symbol Matrix */}
        <section className="lg:col-span-3 rounded-xl border border-[#1d2636] bg-[#0f141e] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              V1 Market Universe
            </h2>
            <span className="text-[11px] text-slate-500">{instruments.length} symbols</span>
          </div>

          <div className="space-y-2">
            {instruments.map((inst) => {
              const isSelected = inst.symbol === selectedSymbol;
              const dsCount = datasets.filter((d) => d.symbol === inst.symbol).length;
              return (
                <button
                  key={inst.symbol}
                  onClick={() => setSelectedSymbol(inst.symbol)}
                  className={`w-full text-left rounded-lg border p-3 transition ${
                    isSelected
                      ? "border-blue-500/60 bg-blue-500/10"
                      : "border-[#1d2636] bg-[#090c12]/60 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-sm text-white">{inst.symbol}</span>
                    <span className="text-[10px] rounded px-1.5 py-0.5 bg-slate-800 text-slate-300">
                      {inst.region === "INDIA_NSE_FO"
                        ? "NSE F&O"
                        : inst.region === "CROSS_ASSET_MACRO"
                        ? "MACRO"
                        : "GLOBAL"}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-0.5 truncate">{inst.display_name}</p>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                    <span>{inst.exchange}</span>
                    <span>{dsCount > 0 ? `${dsCount} TF cached` : "Not synced"}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Center: Multi-TF Price + Pre-Trade Gate Preview */}
        <section className="lg:col-span-6 space-y-4">
          <div className="rounded-xl border border-[#1d2636] bg-[#0f141e] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="text-base font-semibold text-white flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-blue-400" />
                  {selectedSymbol} — {activeInst?.display_name ?? "Market Chart"}
                </h2>
                <p className="text-xs text-slate-400">
                  Parquet + DuckDB Zero-Lookahead Feed • {bars.length} bars loaded
                </p>
              </div>
              <div className="flex items-center gap-1">
                {["1m", "5m", "15m", "1h", "4h", "1d"].map((tf) => (
                  <button
                    key={tf}
                    onClick={() => setSelectedTimeframe(tf)}
                    className={`px-2.5 py-1 rounded text-xs font-medium ${
                      selectedTimeframe === tf
                        ? "bg-blue-600 text-white"
                        : "bg-[#090c12] text-slate-400 hover:text-white border border-[#1d2636]"
                    }`}
                  >
                    {tf}
                  </button>
                ))}
              </div>
            </div>

            <div ref={chartContainerRef} className="w-full rounded-lg overflow-hidden" />
          </div>

          {/* Dataset Coverage Table */}
          <div className="rounded-xl border border-[#1d2636] bg-[#0f141e] p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
              <Layers className="h-3.5 w-3.5 text-blue-400" />
              Cached Parquet Partitions ({selectedSymbol})
            </h3>
            {symbolDatasets.length === 0 ? (
              <p className="text-xs text-slate-500">
                No Parquet partitions cached yet for {selectedSymbol}. Run the ingestion pipeline to
                populate.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-[#1d2636]">
                    <tr>
                      <th className="py-2 pr-3">TF</th>
                      <th className="py-2 pr-3">Rows</th>
                      <th className="py-2 pr-3">Start UTC</th>
                      <th className="py-2 pr-3">End UTC</th>
                      <th className="py-2 pr-3">Size</th>
                      <th className="py-2">Source</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1d2636]/60">
                    {symbolDatasets.map((ds) => (
                      <tr key={`${ds.symbol}-${ds.timeframe}`}>
                        <td className="py-2 pr-3 font-medium text-white">{ds.timeframe}</td>
                        <td className="py-2 pr-3">{ds.row_count.toLocaleString()}</td>
                        <td className="py-2 pr-3 text-slate-400">
                          {ds.start_utc ? ds.start_utc.slice(0, 10) : "-"}
                        </td>
                        <td className="py-2 pr-3 text-slate-400">
                          {ds.end_utc ? ds.end_utc.slice(0, 10) : "-"}
                        </td>
                        <td className="py-2 pr-3">{ds.total_size_mb} MB</td>
                        <td className="py-2 text-slate-400">{ds.sources.join(", ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        {/* Right: Phase 1-4 Decision & Pre-Trade Engine Preview */}
        <section className="lg:col-span-3 rounded-xl border border-[#1d2636] bg-[#0f141e] p-4 space-y-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Pre-Trade Decision Pipeline
          </h2>

          <div className="rounded-lg border border-[#1d2636] bg-[#090c12]/80 p-3 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Phase 0: Omni-Data Vault</span>
              <span className="text-emerald-400 font-medium">ACTIVE</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Phase 1: Structure & Orderflow</span>
              <span className="text-blue-400 font-medium">NEXT</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Phase 2: Strategy & Backtester</span>
              <span className="text-slate-500">QUEUED</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Phase 3: ML Ensemble (LGBM/XGB/TCN)</span>
              <span className="text-slate-500">QUEUED</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Phase 4: Counterfactual + Monte Carlo</span>
              <span className="text-slate-500">QUEUED</span>
            </div>
          </div>

          <div className="rounded-lg border border-blue-500/20 bg-blue-500/5 p-3 text-xs text-slate-300 leading-relaxed">
            <p className="font-semibold text-blue-300 mb-1">Why This Architecture?</p>
            Every trade candidate must pass Data QA, Bull vs. Bear vs. Wait counterfactual scoring,
            calibrated multi-model consensus, and a 5,000-path slippage-aware Monte Carlo gate
            before receiving an Entry Grade.
          </div>
        </section>
      </main>
    </div>
  );
}
