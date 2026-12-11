"use client";

import { useEffect, useRef } from "react";
import {
  ColorType,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
  LineStyle,
} from "lightweight-charts";
import type { FeatureRow, OHLCVBar, PreTradeReport } from "@/lib/api";

export interface Overlays {
  structure: boolean;
  sessionSweeps: boolean;
  pdSweeps: boolean;
  levels: boolean;
}

interface Props {
  bars: OHLCVBar[];
  features: FeatureRow[];
  report: PreTradeReport | null;
  overlays: Overlays;
  onBarClick: (isoUtc: string) => void;
}

const toTime = (iso: string) => Math.floor(new Date(iso).getTime() / 1000) as Time;

const LEVELS: { key: string; color: string; title: string }[] = [
  { key: "pdh", color: "#f59e0b", title: "PDH" },
  { key: "pdl", color: "#f59e0b", title: "PDL" },
  { key: "asia_high", color: "#a78bfa", title: "Asia H" },
  { key: "asia_low", color: "#a78bfa", title: "Asia L" },
  { key: "london_high", color: "#38bdf8", title: "London H" },
  { key: "london_low", color: "#38bdf8", title: "London L" },
];

export default function PriceChart({ bars, features, report, overlays, onBarClick }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const clickRef = useRef(onBarClick);
  clickRef.current = onBarClick;

  // Create the chart once.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = createChart(el, {
      layout: { background: { type: ColorType.Solid, color: "#0f141e" }, textColor: "#94a3b8" },
      grid: { vertLines: { color: "#1a2232" }, horzLines: { color: "#1a2232" } },
      width: el.clientWidth,
      height: 460,
      timeScale: { timeVisible: true, secondsVisible: false },
      crosshair: { mode: 0 },
    });
    candleRef.current = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });
    vwapRef.current = chart.addLineSeries({
      color: "#eab308",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
      title: "VWAP",
    });
    chart.subscribeClick((param) => {
      if (typeof param.time === "number") {
        clickRef.current(new Date(param.time * 1000).toISOString());
      }
    });
    chartRef.current = chart;
    const onResize = () => chart.applyOptions({ width: el.clientWidth });
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  // Data + overlays.
  useEffect(() => {
    const candles = candleRef.current;
    const vwap = vwapRef.current;
    if (!candles || !vwap) return;
    candles.setData(
      bars.map((b) => ({ time: toTime(b.timestamp_utc), open: b.open, high: b.high, low: b.low, close: b.close }))
    );
    // Break the VWAP line where it resets (session boundary = gap or big jump in level).
    const vwapData: ({ time: Time; value: number } | { time: Time })[] = [];
    let prevT: number | null = null;
    let step: number | null = null;
    for (const f of features) {
      const t = toTime(String(f.timestamp_utc)) as number;
      if (prevT !== null && step === null) step = t - prevT;
      if (typeof f.vwap !== "number") {
        vwapData.push({ time: t as Time });
      } else {
        if (prevT !== null && step !== null && t - prevT > step) vwapData.push({ time: (prevT + step) as Time });
        vwapData.push({ time: t as Time, value: f.vwap });
      }
      prevT = t;
    }
    vwap.setData(vwapData.filter((d, i, a) => i === 0 || (d.time as number) > (a[i - 1].time as number)));

    const markers: SeriesMarker<Time>[] = [];
    for (const f of features) {
      const t = toTime(String(f.timestamp_utc));
      if (overlays.structure && f.bos_up) markers.push({ time: t, position: "belowBar", color: "#10b981", shape: "arrowUp", text: "BOS" });
      if (overlays.structure && f.bos_down) markers.push({ time: t, position: "aboveBar", color: "#ef4444", shape: "arrowDown", text: "BOS" });
      if (overlays.structure && f.choch_up) markers.push({ time: t, position: "belowBar", color: "#34d399", shape: "circle", text: "CHoCH" });
      if (overlays.structure && f.choch_down) markers.push({ time: t, position: "aboveBar", color: "#f87171", shape: "circle", text: "CHoCH" });
      if (overlays.pdSweeps && f.sweep_pd_low)
        markers.push({ time: t, position: "belowBar", color: "#f59e0b", shape: "square", text: "PDL sweep" });
      if (overlays.pdSweeps && f.sweep_pd_high)
        markers.push({ time: t, position: "aboveBar", color: "#f59e0b", shape: "square", text: "PDH sweep" });
      if (overlays.sessionSweeps && (f.sweep_asia_low || f.sweep_london_low))
        markers.push({ time: t, position: "belowBar", color: "#a78bfa", shape: "square", text: "sess" });
      if (overlays.sessionSweeps && (f.sweep_asia_high || f.sweep_london_high))
        markers.push({ time: t, position: "aboveBar", color: "#a78bfa", shape: "square", text: "sess" });
    }
    if (report) {
      markers.push({
        time: toTime(report.bar_utc),
        position: "aboveBar",
        color: "#3b82f6",
        shape: "arrowDown",
        text: `eval: ${report.verdict}`,
      });
    }
    markers.sort((a, b) => (a.time as number) - (b.time as number));
    candles.setMarkers(markers);

    // Price lines: latest session levels + candidate bracket.
    const created = [] as ReturnType<typeof candles.createPriceLine>[];
    const last = features[features.length - 1];
    if (last && overlays.levels) {
      for (const lv of LEVELS) {
        const v = last[lv.key];
        if (typeof v === "number") {
          created.push(
            candles.createPriceLine({ price: v, color: lv.color, lineWidth: 1, lineStyle: LineStyle.Dotted, axisLabelVisible: true, title: lv.title })
          );
        }
      }
    }
    if (report?.candidate) {
      const c = report.candidate;
      created.push(candles.createPriceLine({ price: c.entry_ref, color: "#3b82f6", lineWidth: 2, lineStyle: LineStyle.Solid, axisLabelVisible: true, title: "Entry" }));
      created.push(candles.createPriceLine({ price: c.stop, color: "#ef4444", lineWidth: 2, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: "Stop" }));
      created.push(candles.createPriceLine({ price: c.target, color: "#10b981", lineWidth: 2, lineStyle: LineStyle.Dashed, axisLabelVisible: true, title: "Target" }));
    }
    return () => {
      for (const pl of created) candles.removePriceLine(pl);
    };
  }, [bars, features, report, overlays]);

  useEffect(() => {
    if (bars.length) chartRef.current?.timeScale().fitContent();
  }, [bars]);

  return <div ref={containerRef} className="w-full rounded-lg overflow-hidden" />;
}
