export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8010/api/v1";

export async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export interface InstrumentSpec {
  symbol: string;
  display_name: string;
  region: string;
  asset_class: string;
  exchange: string;
  tags: string[];
}

export interface DatasetSummary {
  symbol: string;
  timeframe: string;
  row_count: number;
  start_utc: string | null;
  end_utc: string | null;
  total_size_mb: number;
  sources: string[];
}

export interface GapRecord {
  start_utc: string;
  end_utc: string;
  missing_bars: number;
}

export interface QaReport {
  symbol: string;
  timeframe: string;
  total_rows: number;
  coverage_pct: number | null;
  gap_count: number;
  missing_bars: number;
  spike_count: number;
  largest_gaps: GapRecord[];
  warnings: string[];
  passed: boolean;
}

export interface OHLCVBar {
  timestamp_utc: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export type FeatureRow = Record<string, number | boolean | string | null>;

export interface CheckResult {
  name: string;
  status: "PASS" | "WARN" | "FAIL" | "SKIP";
  detail: string;
}

export interface Thesis {
  side: "LONG" | "SHORT" | "WAIT";
  score: number;
  expectancy_r: number | null;
  p_win: number | null;
  supports: string[];
  conflicts: string[];
  invalidation: string | null;
}

export interface PreTradeReport {
  symbol: string;
  timeframe: string;
  bar_utc: string;
  evaluated_at_utc: string;
  mode: "live" | "replay";
  checks: CheckResult[];
  candidate: {
    setup: string;
    side: number;
    entry_ref: number;
    stop: number;
    target: number;
    rr: number;
    risk_atr: number;
  } | null;
  theses: Thesis[];
  analogs: {
    n: number;
    win_rate: number | null;
    expectancy_r: number | null;
    median_mfe_r: number | null;
    median_mae_r: number | null;
    matched_on: string;
  } | null;
  monte_carlo: {
    paths: number;
    p_win: number;
    expectancy_r: number;
    r_p5: number;
    r_p50: number;
    r_p95: number;
    mae_p95_r: number | null;
    breakeven_win_rate: number;
    risk_of_ruin_100: number;
    ruin_drawdown_pct: number;
  } | null;
  model_votes: { name: string; p_win: number | null; expectancy_r: number | null; status: string; detail: string }[];
  sizing: { risk_pct: number; kelly_fraction: number | null; risk_amount: number; units: number; lots: number } | null;
  score: number;
  grade: string;
  verdict: "APPROVED" | "RESEARCH_ONLY" | "WAIT" | "BLOCKED";
  notes: string[];
}

export interface ModelMetrics {
  auc: number | null;
  brier: number;
  brier_base_rate: number;
  base_expectancy_r: number;
  taken: number;
  oos_candidates: number;
  taken_expectancy_r: number | null;
  rejected_expectancy_r: number | null;
  sequential_trades: number;
  sequential_expectancy_r: number | null;
  sequential_total_r: number | null;
  dsr: { dsr?: number; sharpe?: number; sr0?: number };
  calibration: { p_mean: number; win_rate: number; n: number }[];
}

export interface ModelEntry {
  name: string;
  symbol: string;
  timeframe: string;
  validated: boolean;
  candidates: number;
  features: number;
  logreg: ModelMetrics | null;
  lgbm: ModelMetrics | null;
  folds: { test_start: string; n_test: number; auc: number | null; base_e: number; taken: number; taken_e: number | null }[];
  shap_top: [string, number][];
}

export interface BacktestRow {
  symbol: string;
  tf: string;
  strategy: string;
  trades: number;
  win_rate?: number;
  expectancy_r?: number;
  frictionless_expectancy_r?: number | null;
  profit_factor?: number | null;
  max_drawdown_r?: number;
  sharpe_daily_ann?: number | null;
  avg_cost_r?: number;
  trades_per_year?: number;
}

export const fmt = {
  pct: (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`),
  r: (v: number | null | undefined, d = 3) => (v == null ? "—" : `${v >= 0 ? "+" : ""}${v.toFixed(d)}R`),
  num: (v: number | null | undefined, d = 2) => (v == null ? "—" : v.toFixed(d)),
};
