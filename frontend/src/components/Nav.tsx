"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Activity, ShieldCheck } from "lucide-react";
import { fetchJson } from "@/lib/api";

const LINKS = [
  { href: "/terminal", label: "Terminal" },
  { href: "/backtest", label: "Backtest Lab" },
  { href: "/models", label: "Model Arena" },
  { href: "/data", label: "Data Hub" },
];

export default function Nav() {
  const pathname = usePathname();
  const [mode, setMode] = useState<string>("…");
  const [apiOk, setApiOk] = useState<boolean | null>(null);

  useEffect(() => {
    fetchJson<{ execution_mode: string }>("/health")
      .then((h) => {
        setMode(h.execution_mode);
        setApiOk(true);
      })
      .catch(() => setApiOk(false));
  }, []);

  return (
    <header className="border-b border-terminal-border bg-terminal-panel px-5 py-2.5 flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-6">
        <Link href="/terminal" className="flex items-center gap-2">
          <span className="h-7 w-7 rounded-md bg-blue-600/20 border border-blue-500/40 flex items-center justify-center">
            <Activity className="h-3.5 w-3.5 text-blue-400" />
          </span>
          <span className="text-sm font-semibold tracking-wide text-white">
            AlphaTerminal <span className="text-blue-400 font-normal">v0.5</span>
          </span>
        </Link>
        <nav className="flex gap-1">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className={`px-3 py-1.5 rounded text-xs font-medium ${
                pathname?.startsWith(l.href)
                  ? "bg-blue-600/20 text-blue-300 border border-blue-500/40"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              {l.label}
            </Link>
          ))}
        </nav>
      </div>
      <div className="flex items-center gap-2 text-xs">
        <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-emerald-300">
          <ShieldCheck className="h-3.5 w-3.5" />
          {mode}
        </span>
        <span
          className={`rounded border px-2 py-1 ${
            apiOk === false
              ? "border-red-500/40 bg-red-500/10 text-red-300"
              : "border-slate-700 text-slate-400"
          }`}
        >
          API {apiOk === null ? "…" : apiOk ? "online" : "offline"}
        </span>
      </div>
    </header>
  );
}
