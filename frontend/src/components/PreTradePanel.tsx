"use client";

import type { PreTradeReport } from "@/lib/api";
import { fmt } from "@/lib/api";

const VERDICT_STYLE: Record<PreTradeReport["verdict"], string> = {
  APPROVED: "border-emerald-500/60 bg-emerald-500/15 text-emerald-300",
  RESEARCH_ONLY: "border-sky-500/60 bg-sky-500/10 text-sky-300",
  WAIT: "border-amber-500/60 bg-amber-500/10 text-amber-300",
  BLOCKED: "border-red-500/60 bg-red-500/10 text-red-300",
};

const CHECK_STYLE: Record<string, string> = {
  PASS: "text-emerald-400",
  WARN: "text-amber-400",
  FAIL: "text-red-400",
  SKIP: "text-slate-500",
};

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-terminal-border bg-terminal-bg/70 p-3">
      <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">{title}</h3>
      {children}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between text-xs py-0.5">
      <span className="text-slate-400">{label}</span>
      <span className="text-slate-100 tabular-nums">{value}</span>
    </div>
  );
}

export default function PreTradePanel({ report, loading, error }: { report: PreTradeReport | null; loading: boolean; error: string | null }) {
  if (error) return <p className="text-xs text-red-300">{error}</p>;
  if (loading && !report) return <p className="text-xs text-slate-400">Evaluating…</p>;
  if (!report) return <p className="text-xs text-slate-500">Click a bar to replay the pre-trade gate.</p>;

  return (
    <div className={`space-y-3 ${loading ? "opacity-60" : ""}`}>
      <div className={`rounded-lg border p-3 ${VERDICT_STYLE[report.verdict]}`}>
        <div className="flex items-center justify-between">
          <span className="text-lg font-bold tracking-wide">{report.verdict.replace("_", " ")}</span>
          <span className="text-sm font-semibold">
            {report.grade} · {report.score.toFixed(0)}/100
          </span>
        </div>
        <p className="text-[11px] mt-1 opacity-80">
          {report.mode === "replay" ? "Replay" : "Live"} · bar {report.bar_utc.slice(0, 16).replace("T", " ")} UTC
        </p>
      </div>

      <Section title="Hard pre-trade checklist">
        <ul className="space-y-1">
          {report.checks.map((c) => (
            <li key={c.name} className="text-xs flex gap-2">
              <span className={`w-10 shrink-0 font-semibold ${CHECK_STYLE[c.status]}`}>{c.status}</span>
              <span className="text-slate-300">
                <span className="text-slate-400">{c.name}:</span> {c.detail}
              </span>
            </li>
          ))}
        </ul>
      </Section>

      {report.candidate && (
        <Section title={`Candidate · ${report.candidate.setup}`}>
          <Stat label="Side" value={report.candidate.side === 1 ? "LONG" : "SHORT"} />
          <Stat label="Entry (ref) / Stop / Target" value={`${report.candidate.entry_ref.toFixed(2)} / ${report.candidate.stop.toFixed(2)} / ${report.candidate.target.toFixed(2)}`} />
          <Stat label="R:R · risk" value={`${report.candidate.rr.toFixed(2)} · ${report.candidate.risk_atr.toFixed(2)} ATR`} />
        </Section>
      )}

      <Section title="Why: Long vs Short vs Wait">
        <div className="space-y-2">
          {report.theses.map((t) => (
            <div key={t.side}>
              <div className="flex items-center justify-between text-xs">
                <span className={`font-semibold ${t.side === "LONG" ? "text-emerald-300" : t.side === "SHORT" ? "text-red-300" : "text-amber-300"}`}>{t.side}</span>
                <span className="text-slate-400 tabular-nums">
                  {t.score.toFixed(0)} · E {fmt.r(t.expectancy_r)} · p {fmt.pct(t.p_win)}
                </span>
              </div>
              <div className="h-1.5 rounded bg-slate-800 mt-1">
                <div
                  className={`h-1.5 rounded ${t.side === "LONG" ? "bg-emerald-500" : t.side === "SHORT" ? "bg-red-500" : "bg-amber-500"}`}
                  style={{ width: `${Math.max(2, t.score)}%` }}
                />
              </div>
              {t.supports.map((s) => (
                <p key={s} className="text-[11px] text-emerald-300/80">+ {s}</p>
              ))}
              {t.conflicts.map((s) => (
                <p key={s} className="text-[11px] text-red-300/80">− {s}</p>
              ))}
              {t.invalidation && t.side !== "WAIT" && <p className="text-[11px] text-slate-500">Invalidation: {t.invalidation}</p>}
            </div>
          ))}
        </div>
      </Section>

      {report.analogs && (
        <Section title={`Historical analogs (n=${report.analogs.n})`}>
          <Stat label="Win rate" value={fmt.pct(report.analogs.win_rate)} />
          <Stat label="Expectancy (net of costs)" value={fmt.r(report.analogs.expectancy_r)} />
          <Stat label="Median MFE / MAE" value={`${fmt.num(report.analogs.median_mfe_r)}R / ${fmt.num(report.analogs.median_mae_r)}R`} />
          <p className="text-[10px] text-slate-500 mt-1">{report.analogs.matched_on}</p>
        </Section>
      )}

      {report.monte_carlo && (
        <Section title={`Monte Carlo (${report.monte_carlo.paths.toLocaleString()} paths)`}>
          <Stat label="P(win) vs breakeven" value={`${fmt.pct(report.monte_carlo.p_win)} vs ${fmt.pct(report.monte_carlo.breakeven_win_rate)}`} />
          <Stat label="Expected value" value={fmt.r(report.monte_carlo.expectancy_r)} />
          <Stat label="R p5 / p50 / p95" value={`${report.monte_carlo.r_p5} / ${report.monte_carlo.r_p50} / ${report.monte_carlo.r_p95}`} />
          <Stat label="MAE p95" value={`${fmt.num(report.monte_carlo.mae_p95_r)}R`} />
          <Stat label={`P(${report.monte_carlo.ruin_drawdown_pct}% DD in 100 trades)`} value={fmt.pct(report.monte_carlo.risk_of_ruin_100, 2)} />
        </Section>
      )}

      <Section title="Model votes">
        {report.model_votes.map((v) => (
          <div key={v.name} className="text-xs py-0.5">
            <div className="flex justify-between">
              <span className="text-slate-300">{v.name}</span>
              <span className="tabular-nums text-slate-100">p {fmt.pct(v.p_win)} · {fmt.r(v.expectancy_r)}</span>
            </div>
            <p className={`text-[10px] ${v.status === "VALIDATED" ? "text-emerald-400" : "text-slate-500"}`}>
              {v.status} {v.detail && `· ${v.detail}`}
            </p>
          </div>
        ))}
      </Section>

      {report.sizing && (
        <Section title="Risk sizing (¼ Kelly, capped)">
          <Stat label="Kelly fraction" value={fmt.num(report.sizing.kelly_fraction, 3)} />
          <Stat label="Risk" value={`${report.sizing.risk_pct}% = ${report.sizing.risk_amount}`} />
          <Stat label="Size" value={`${report.sizing.lots} lots (${report.sizing.units} units)`} />
        </Section>
      )}

      {report.notes.length > 0 && (
        <ul className="text-[11px] text-slate-400 space-y-1 list-disc pl-4">
          {report.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
