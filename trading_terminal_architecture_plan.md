# Institutional Multi-Angle Trading Intelligence & Execution Terminal — Architecture & Implementation Plan

> **Objective:** Build an extraordinary, institutional-grade trading research, pre-trade validation, simulation, and execution terminal that fuses multi-source market data, multi-strategy market structure, calibrated ML ensembles, counterfactual "Why This Trade?" reasoning, and Monte Carlo pre-trade stress testing—designed to maximize **entry precision, risk-adjusted expectancy, and trader discipline**.

---

## 1. Verified Workspace Audit (`d:\Trading`)

Before designing from scratch, we audited your existing projects and datasets in `d:\Trading`. You already own substantial building blocks that this terminal can unify rather than reinvent:

| Asset / Folder | Verified Capabilities & Datasets | Role in New Terminal |
| :--- | :--- | :--- |
| **[AstraQuant](file:///D:/Trading/AstraQuant/README.md)** | Python 3.12 (`uv`), FastAPI, TimescaleDB, Parquet + DuckDB, Next.js + TypeScript + Tailwind; Sprint 0–3A complete (`MarketDataPort`, QA gates, capability profiles, contract master). **Note:** Currently governed by `TASKS.md` gate (`STOPPED AFTER SPRINT 3B PLANNING`, `VIRTUAL_ONLY`, NSE F&O focus). | Reference blueprint for **Data Quality, Fail-Closed Provenance, Parquet/DuckDB storage, and Next.js + Lightweight Charts UI**. Kept untouched unless you authorize modifying it. |
| **[Project Sentinel](file:///D:/Trading/Project%20Sentinel/Phase_0_Architecture.md)** | 18-phase modular architecture (`Phase_0`–`Phase_18`): decoupled `StructureEngine`, `LiquidityEngine`, `ZoneEngine` (OB/FVG), `VWAPEngine`, `VolumeProfileEngine`, `DeltaEngine`, `AbsorptionEngine`, `SessionEngine`, `MarketRegimeEngine`, `RiskEngine`, and `DecisionEngine` (`Phase_12`). | Domain blueprint for the **Confluence, Market Structure, Session, and Liquidity Feature Engines**. |
| **[Orderflow Bot](file:///D:/Trading/Orderflow%20Bot/vwap_expansion_backtest.py)** | `XAUUSD_M1_TICKSTORY_2021_2025.csv` (124.26 MB), `XAUUSD_M1_TICKSTORY_2018_2025.csv` (63.95 MB), `levels_engine.py`, `M15_VWAP.py`, `vwap_expansion_backtest.py`. | Immediate **7-year Gold (`XAUUSD`) M1 historical dataset** for training, walk-forward backtesting, and VWAP/levels modeling. |
| **[Entry Model Bot](file:///D:/Trading/Entry%20Model%20Bot/Black%20Crows/analyze_one_trade_per_side.py)** | 10-year backtest datasets (`Year 2016.xlsx`–`Year 2026.xlsx`), multi-pair 1M/3M datasets (`XAUUSD`, `EURUSD`, `GBPUSD`, `USDCAD`, `AUDUSD`), and excursion/weekly audit scripts. | Benchmark trade-level datasets & multi-pair validation fixtures. |
| **[forex_hedge_algo](file:///D:/Trading/forex_hedge_algo/correlation_trade.py)** | `correlation_trade.py`, `mataf_correlation.py`, `mt5_trader.py`, multi-timeframe FX correlation matrices (`5min`, `15min`, `hourly`, `4h`, `daily`, `long`). | Blueprint for **Cross-Asset Correlation Engine & MT5 Execution Bridge**. |
| **[Trend Scalper](file:///D:/Trading/Trend%20Scalper/simulate_scenarios.js)** | `gold_m5_data.json` (1.57 MB), `analyze_excursions.js`, `optimize_matrix.js`, `simulate_scenarios.js`. | MFE/MAE excursion & scenario testing reference. |
| **[PipSync](file:///D:/Trading/PipSync/Project.md)** | Next.js + TypeScript + Node.js + PostgreSQL + Python Telethon signal/MT5 architecture with strict safety gating. | Reference for external signal ingestion & broker state reconciliation. |
| **[YTT 30 Days Challenge](file:///D:/Trading/YTT%2030%20Days%20Challenge/judas%20-%20v6%20Updated/YTT_ICT_Judas_Swing_A_v6_Final_Defaults.pine)** & **[QuantHybrid](file:///D:/Trading/QuantHybrid/ICT_Unicorn.mq5)** | Pine Script & MQL5 implementations of Asian sweep, 9:30 sweep/breakout, iFVG, Judas Swing, Gold Liquidity Sweep, ICT Unicorn, `Gold_Session_Pro`. | Library of **Rule-Based Strategy Candidates** to encode, backtest, and ensemble inside the terminal. |

> [!IMPORTANT]
> **Architectural Isolation Decision:** Because `AstraQuant` has an active Sprint 3B governance lock (`Strictly Virtual-Only`) and `PipSync` has its own Milestone 1 read-only contract, we recommend building the new system as a dedicated workspace root (e.g., `D:\Trading\AlphaTerminal`) that **imports/converts your verified datasets** (`XAUUSD` Tickstory CSVs, multi-pair datasets, correlation CSVs) cleanly without breaking `AstraQuant` or `PipSync`.

---

## 2. Core Engineering Philosophy (How Top Quant Firms Design This)

Retail dashboards paint indicators on a chart and fire binary signals. Institutional desks (Two Sigma, Citadel, Jane Street style) treat **every candidate trade as a falsifiable hypothesis** that must survive **5 independent gates** before capital is risked:

1. **Multi-Source Data Integrity:** Never run models on stale quotes, spread spikes, missing bars, or unverified timestamps. Every feature knows its exact `point-in-time` timestamp (zero lookahead bias).
2. **Multi-Angle Hypothesis Generation:** Combine **Price/Structure (ICT/SMC)**, **Volume/Orderflow (VWAP/VP/Delta)**, **Cross-Asset Context (DXY, Yields, VIX, Correlated Pairs)**, **Regime (Hurst, Volatility, Session)**, and **ML Ensembles** so no single blind spot dominates.
3. **Counterfactual "Why This Trade?" Reasoning:** Don't just score *Long = 84*. Score **Bull Thesis vs. Bear Thesis vs. No-Trade (Chop/Trap)** simultaneously, rank why Long dominates all alternatives, and explicitly print **what invalidates the trade**.
4. **Pre-Trade Micro-Simulation:** Before clicking Buy/Sell (or letting automation execute), simulate thousands of regime-conditioned paths including **real spread, slippage, commissions, and stop-hunting noise** to compute true Expected Value ($\text{EV}$), $P(\text{TP before SL})$, and portfolio drawdown impact.
5. **Strict Train/Test Separation:** All ML models are trained using **Purged & Embargoed Walk-Forward Cross-Validation** with **Meta-Labeling** (predicting whether a setup succeeds *and* optimal bet size) and calibrated probabilities (Platt / Isotonic scaling)—never in-sample curve fitting.

---

## 3. High-Level System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Omni-Data Fabric (Zero-Lookahead)"]
        MD["Market Feeds: MT5 / Broker API / Polygon / Yahoo / Binance"]
        HD["Historical Vault: Tickstory CSV, Parquet, Multi-Pair OHLCV"]
        CA["Cross-Asset & Macro: DXY, US10Y, VIX, Economic Calendar"]
        QA["Data QA & Freshness Gate: Sequence, Spread, Gap, Clock Check"]
        MD --> QA
        HD --> QA
        CA --> QA
    end

    subgraph Storage["2. Dual-Engine Storage"]
        TSDB[("PostgreSQL + TimescaleDB\nSymbols, Regimes, Trade Ledger, Model Registry, Audit Log")]
        DUCK[("Apache Parquet + DuckDB\nTicks, M1-D1 OHLCV, Feature Vectors, Sim Results")]
    end

    QA --> TSDB
    QA --> DUCK

    subgraph FeatureLayer["3. Multi-Angle Feature & Strategy Engine"]
        MS["Market Structure & SMC\nBOS/CHoCH, FVG, OB, Sweeps, Sessions"]
        OF["Orderflow & AMT\nAnchored VWAP, POC/VAH/VAL, Delta/CVD, Absorption"]
        RG["Quant Regime & Cross-Asset\nHurst (R/S, DFA), Vol Percentile, Pair Correlations"]
        ST["Strategy Zoo\nJudas Swing, VWAP Expansion, Liquidity Sweep, Mean-Rev, Breakout"]
    end

    DUCK --> FeatureLayer

    subgraph Intelligence["4. Multi-Model ML & Meta-Labeling Core"]
        M1["Model A: LightGBM / XGBoost\n(Tabular Multi-TF + Regime)"]
        M2["Model B: Temporal Net (TCN/GRU)\n(Sequential Bar/Microstructure)"]
        M3["Model C: Bayesian / Ridge Regime\n(Linear Factor & Calibration)"]
        ENS["Meta-Labeler & Calibrator\nRegime-Weighted Probability P(Win), Disagreement Score"]
        FeatureLayer --> M1 & M2 & M3
        M1 & M2 & M3 --> ENS
    end

    subgraph PreTrade["5. Pre-Trade Check, Counterfactual & Simulation Gate"]
        CF["Counterfactual Thesis Engine\nBull vs Bear vs Wait + Invalidation Price"]
        MC["Monte Carlo & Cost Simulator\n5,000 Paths: Spread, Slippage, Fees, MAE/MFE, P(TP<SL)"]
        SC["Entry Quality Grader (0-100)\nA+ / A / B / C / REJECT + Attribution"]
        RGATE["Deterministic Risk & Portfolio Gate\nFractional Kelly, Max Daily DD, Correlation Cap, News Blackout"]
        ENS --> CF --> MC --> SC --> RGATE
    end

    subgraph Terminal["6. Institutional Terminal UI (Next.js + TS + Lightweight Charts)"]
        SCAN["Multi-Symbol Opportunity Matrix"]
        CHART["Multi-TF Chart + Structure/VWAP/Sim Overlays"]
        WHY["'Why This Entry?' Attribution & Counter-Thesis Panel"]
        SIMUI["Pre-Trade Monte Carlo & Risk Sizing Cockpit"]
        EXEC["Execution Bridge (Paper / Armed Demo / Live MT5/Broker)"]
    end

    RGATE --> Terminal
    EXEC --> TSDB
```

---

## 4. Detailed Subsystem Design

### A. Omni-Data Collection & Quality Gate
Every symbol tracked by the terminal is backed by a **Multi-Aspect Data Snapshot** (`SymbolContextSnapshot`):
1. **Multi-Timeframe Price Action:** Synced `1m`, `5m`, `15m`, `1h`, `4h`, `1D` (plus raw ticks / `L1` bid-ask spread where available).
2. **Microstructure & Liquidity:** Bid/Ask spread, spread-to-ATR ratio, volume relative to session time-of-day (RVOL), VWAP distance ($\sigma$), Volume Profile (`POC`, `VAH`, `VAL`, `HVN`, `LVN`), and inferred/observed Delta/CVD.
3. **Cross-Asset & Macro Context:**
   - For **Forex / Gold (`XAUUSD`)**: `DXY`, `US10Y` yield, `SPX`/`VIX`, correlated FX pairs (leveraging your `forex_hedge_algo` matrices).
   - For **Equities / Index Futures (`NIFTY`, `NQ`, `AAPL`, etc.)**: Index/sector ETF beta, breadth/VIX, pre-market/overnight high-low, earnings/macro event calendar.
4. **Hard Data-Quality Gate (Fail-Closed):**
   - Rejects entries if quote age > threshold, spread > $k \times \text{median spread}$, missing bars exist in lookback window, or a high-impact news event (e.g., CPI/FOMC/NFP/RBI) is within the blackout buffer (unless an event-specific strategy is explicitly enabled).

### B. Multi-Angle Strategy & Feature Matrix
Instead of trusting one viewpoint, the backend computes **6 orthogonal analytical dimensions** on every bar/signal:

| Angle | Key Signals & Metrics Computed | Inspiration from Workspace |
| :--- | :--- | :--- |
| **1. Higher-Timeframe Structure** | Swing highs/lows, BOS/CHoCH, Premium/Discount equilibrium, HTF Supply/Demand & Order Blocks | `Project Sentinel` (`StructureEngine`, `ZoneEngine`) |
| **2. Liquidity & Session Timing** | Asian/London/NY/NSE session ranges, Kill Zones, PDH/PDL, Equal Highs/Lows, Sweep detection | `Project Sentinel` (`SessionEngine`, `LiquidityEngine`), `YTT` Pine scripts |
| **3. Volume, VWAP & Auction Theory** | Session & Anchored VWAP + $\pm 1\sigma, 2\sigma$ bands, POC/VAH/VAL migration, Delta divergence, Absorption | `Orderflow Bot`, `AstraQuant` Sprint 4 |
| **4. Quantitative Regime** | Rolling Hurst Exponent (trend vs. mean-reversion), ADX/Efficiency Ratio, Volatility Regime (ATR percentile, Yang-Zhang / Garman-Klass vol) | `AstraQuant` Sprint 3B (`RESEARCH_METHODOLOGY.md`) |
| **5. Cross-Asset Divergence** | Rolling correlation breakdown, SMT divergence (e.g., `XAUUSD` vs `DXY` or `EURUSD` vs `GBPUSD`), relative strength | `forex_hedge_algo`, ICT SMT |
| **6. Cost & Microstructure Friction** | Current spread in ticks/pips, estimated slippage by order size vs. bar volume, swap/commission drag as % of target TP | `AstraQuant` cost model |

### C. Multi-Model Training & Meta-Labeling Pipeline (Zero-Leakage)
To deliver *"trained and run on multiple models of trained data with proper strategy"*, we separate **Signal Generation** from **ML Conviction & Sizing**:

1. **Primary Candidate Generators (Strategies):**
   - Strategy 1: *Liquidity Sweep + FVG / iFVG Reversal*
   - Strategy 2: *Session VWAP Expansion / Mean-Reversion*
   - Strategy 3: *Opening Range / Kill-Zone Breakout*
   - Strategy 4: *Cross-Asset Statistical Divergence / Hedge*
2. **Triple-Barrier Labeling (Historical Training Target):**
   - For every historical candidate setup, label outcome using realistic **Triple-Barrier Method**:
     - Upper Barrier: $+k_{\text{TP}} \times \text{ATR}$ (minus spread/slippage)
     - Lower Barrier: $-k_{\text{SL}} \times \text{ATR}$ (plus spread/slippage)
     - Time Barrier: Max holding bars (exit at market)
3. **Diverse Model Ensemble:**
   - **Model 1 (`LightGBM` + `XGBoost`):** Captures non-linear feature interactions (e.g., *sweep + low spread + NY open + Hurst > 0.55*).
   - **Model 2 (`CatBoost` / Regularized Logistic / Ridge):** Low-variance calibrated baseline to detect overfitting in boosted trees.
   - **Model 3 (`PyTorch TCN` or `1D-CNN / GRU`):** Reads raw normalized multi-timeframe price/volume sequences (shape of wick rejection, displacement velocity).
   - **Model 4 (`Regime-Conditioned Empirical Win-Rate`):** Non-parametric nearest-neighbor / historical regime lookup (*"Last 150 times this exact setup appeared in High-Vol Trending regime, what happened?"*).
4. **Validation Protocol (Anti-Overfitting):**
   - **Purged & Embargoed Walk-Forward Validation** (rolling train window → embargo gap → out-of-sample test window) so future bar overlaps never leak into training.
   - **Deflated Sharpe Ratio (DSR)** & **Probability of Backtest Overfitting (PBO)** reported for every model version in the Model Registry.
   - **Probability Calibration:** Raw model scores are calibrated (Isotonic / Platt on OOF predictions) so a reported `72%` win probability actually wins ~72% of the time out-of-sample.

### D. Pre-Trade Check, Counterfactual Engine & Entry Quality Scorecard
This is the signature feature you described—**answering WHY we enter, WHY this view beats all other views, and passing every check before execution**:

```
Candidate Setup (e.g., XAUUSD LONG @ 2642.50 | SL 2636.00 | TP 2655.50)
│
├── 1. HARD PRE-TRADE CHECKLIST (Any FAIL = BLOCKED)
│   [PASS] Feed Freshness: 180ms (< 2000ms limit)
│   [PASS] Spread Check: $0.18 (0.04x ATR — normal)
│   [PASS] News Filter: Next Red-Folder Event in 3h 15m
│   [PASS] Portfolio Risk: Daily DD -0.4% (Limit -3.0%), Open Correlated Risk OK
│   [PASS] Volatility Regime: Trending Expansion (Hurst 0.61) — Strategy Compatible
│
├── 2. MULTI-ANGLE COUNTERFACTUAL ("Why LONG vs SHORT vs WAIT?")
│   • LONG Score:  86 / 100  (Net EV: +0.48R)  <-- SELECTED
│   • SHORT Score: 24 / 100  (Invalidated: D1/H4 bullish BOS + London SSL swept)
│   • WAIT Score:  38 / 100  (Risk: Minor H1 FVG overhead at 2648 — partial target note)
│   • Disagreement / Conflict Notes:
│       - [Conflict] M5 RSI overbought (72) -> offset by strong CVD absorption at 2640
│   • Exact Invalidation Condition: Close below 2635.80 (15m) or DXY breaks > 106.45
│
├── 3. ENSEMBLE MODEL VOTES (Out-of-Sample Calibrated)
│   • LightGBM Meta-Model:     P(Win) = 68.4%  (Top drivers: SweepDepth, VWAP_Z, DXY_Div)
│   • XGBoost Regime Model:    P(Win) = 66.1%
│   • TCN Sequence Model:      P(Win) = 71.0%
│   • Empirical Regime Analog: 64.2% across 95 historical matches (Median MFE: +2.4R)
│   • Ensemble Consensus:      67.4% | Model Agreement: HIGH (std = 2.5%)
│
├── 4. PRE-TRADE MONTE CARLO SIMULATION (5,000 Paths w/ Slippage & Spread)
│   • Simulated P(TP before SL): 64.8%  |  Breakeven Win% at 2.0R: 33.3%
│   • Net Expected Value: +0.89R (+$445 per $500 risk after $18 est. cost)
│   • 95th Percentile Adverse Excursion (MAE): 0.78R -> SL survives 95% of noise
│   • 100-Trade Forward Risk of Ruin (at 0.75% risk): < 0.2%
│
└── FINAL ENTRY VERDICT: [ GRADE A | 86/100 | APPROVED | Suggested Size: 0.75% (0.77 lots) ]
```

---

## 5. Terminal UI/UX Design (Next.js + TypeScript + TradingView Lightweight Charts)

A sleek, high-density institutional dark workspace organized into **5 core views**:

1. **Command Cockpit (`/terminal` — Primary Live View):**
   - **Left Rail:** Multi-Symbol Opportunity Scanner sorted by *Entry Quality Score*, showing Regime badge, Bias, Consensus %, Spread, and Status (`GRADE A+`, `WAIT`, `BLOCKED`).
   - **Center Top:** Interactive **Multi-Timeframe Chart** (Lightweight Charts + custom primitives) plotting Candles, Anchored/Session VWAP bands, Volume Profile (`POC/VAH/VAL`), Liquidity Sweeps, FVG/OB zones, and projected Entry / SL / TP / Invalidation lines.
   - **Center Bottom:** **Monte Carlo Equity Fan & MFE/MAE Distribution** + live **Pre-Trade Checklist Strip**.
   - **Right Rail (The Decision Brain):** **"Why This Trade?" Panel** — Bull vs. Bear vs. Wait breakdown, SHAP/feature attribution drivers, Model Agreement breakdown, and One-Click **Simulate / Paper Execute / Broker Execute** ticket with auto-calculated position size.
2. **Backtest & Scenario Lab (`/backtest`):**
   - Run vectorized & event-driven backtests across your historical datasets (`XAUUSD` 2018–2025, FX pairs, equities) with realistic spread/slippage stress sliders, walk-forward equity curves, drawdown duration heatmaps, and regime-by-regime breakdown.
3. **Model & Strategy Arena (`/models`):**
   - Compare all trained models (`LightGBM`, `XGBoost`, `TCN`, Rule Strategies, Meta-Ensemble) side-by-side: OOS Sharpe, Profit Factor, Calibration Curves, DSR, Feature Importance, and Regime Heatmaps.
4. **Data & Correlation Hub (`/data`):**
   - Live feed health, spread monitor, cross-asset correlation matrix (`DXY`, `US10Y`, `VIX`, FX pairs), economic calendar blackout timer, and Parquet/DuckDB dataset manager.
5. **Trade Journal & Drift Audit (`/journal`):**
   - Records **every pre-trade snapshot** alongside the actual outcome (actual fill, real slippage, MFE/MAE, whether trader followed or overrode the grade, and model calibration drift alerts).

---

## 6. Approved Technology Stack

Aligned with your existing skills and `AstraQuant`'s proven foundation:
- **Backend & Quant/ML Core:** Python 3.12 (`uv`), FastAPI + WebSockets, Polars, DuckDB, NumPy, SciPy, Statsmodels, scikit-learn, LightGBM, XGBoost, PyTorch (for TCN/GRU sequence model), Pytest.
- **Storage:** PostgreSQL + TimescaleDB (metadata, model registry, audit trail, trade ledger) + Hive-partitioned Apache Parquet + DuckDB (fast multi-year tick/M1 scans and feature computation).
- **Frontend Terminal:** Next.js (App Router), TypeScript (`strict: true`), Tailwind CSS, TradingView Lightweight Charts + custom canvas/primitive overlays, ECharts/Recharts for Monte Carlo fans & calibration curves.
- **Execution Adapters (Pluggable & Safety-Gated):**
  1. `PaperExecutionAdapter` (default, built-in realistic fill + slippage simulator)
  2. `MT5ExecutionAdapter` (for Forex/Gold `XAUUSD`, reusing `forex_hedge_algo` MT5 bridge patterns—disabled unless explicitly armed)
  3. `StockBrokerAdapter` (pluggable interface for Interactive Brokers / Alpaca / NSE broker APIs later).

---

## 7. Phased Implementation Roadmap

### Phase 0: Workspace & Data Unification (Days 1–2)
- Scaffold `D:\Trading\AlphaTerminal` (FastAPI backend + Next.js frontend + Docker TimescaleDB + Parquet/DuckDB store).
- Build ingestion pipelines for your existing verified datasets (`XAUUSD_M1_TICKSTORY_2018_2025.csv`, `Entry Model Bot` pairs, `gold_m5_data.json`, `forex_hedge_algo` correlations) + live/historical API connectors (`yfinance` / `MT5` / broker feed).
- Enforce zero-lookahead UTC alignment and QA checks.

### Phase 1: Multi-Angle Feature & Market Structure Engine (Days 3–5)
- Implement deterministic, vectorized + bar-by-bar feature engines (Polars/NumPy):
  - Structure (Swings, BOS/CHoCH, Premium/Discount)
  - Liquidity & Sessions (Asian/London/NY/NSE ranges, PDH/PDL, Sweeps)
  - Orderflow/AMT (Anchored VWAP + bands, Rolling Volume Profile `POC/VAH/VAL`, Delta/CVD proxy)
  - Quant Regime (Hurst exponent, ATR volatility percentiles, cross-asset correlation).

### Phase 2: Strategy Zoo & Realistic Event-Driven Backtester (Days 6–8)
- Encode core strategies (Liquidity Sweep + FVG, VWAP Expansion/Reversion, Session Breakout, Statistical Divergence).
- Build event-driven + vectorized backtester with bid/ask spread, dynamic slippage, commissions, MFE/MAE excursion tracking, and Walk-Forward engine.

### Phase 3: Multi-Model Training, Calibration & Meta-Labeling (Days 9–12)
- Implement Triple-Barrier labeler and Purged/Embargoed Walk-Forward CV trainer.
- Train & register `LightGBM`, `XGBoost`, `CatBoost`/Calibrated Linear, and `TCN` sequence models on `XAUUSD` (2018–2025) and FX/stock datasets.
- Add SHAP feature attribution + regime-conditioned calibration & DSR overfitting checks.

### Phase 4: Pre-Trade Decision, Counterfactual & Monte Carlo Engine (Days 13–15)
- Build the real-time **Pre-Trade Gate**:
  - Bull vs. Bear vs. Wait counterfactual comparator + exact invalidation level
  - 5,000-path pre-trade Monte Carlo simulator ($P(\text{TP} < \text{SL})$, Net EV, 95% MAE)
  - 0–100 Entry Quality Scorer + Fractional Kelly / Risk Sizing Calculator.

### Phase 5: Institutional Terminal UI (Days 16–20)
- Build the 5-tab Next.js cockpit (`/terminal`, `/backtest`, `/models`, `/data`, `/journal`) with live WebSocket updates, Lightweight Charts overlays, Monte Carlo fan charts, and full "Why This Trade?" attribution cards.

### Phase 6: Execution Bridge, Paper-to-Live Guardrails & Drift Monitoring (Days 21+)
- Connect Paper Simulator + optional MT5/Stock execution adapter behind hardware-style safety locks (max daily loss kill switch, max position/correlation cap, stale-quote block, explicit arming toggle).
- Automated post-trade attribution & model calibration drift alerts.

---

## 8. Locked V1 Decisions (Confirmed & Verified)

1. **Target Folder & Isolation:** Separate project at **`D:\Trading\AlphaTerminal`** (reusing verified datasets from `Orderflow Bot`, `Entry Model Bot`, and `forex_hedge_algo`, while keeping `AstraQuant` and `PipSync` untouched; separate Docker PostgreSQL/TimescaleDB on port `5434`).
2. **Primary Markets & Instruments for V1:**
   - **Global / CFD / Futures:** `XAUUSD` (Gold) + `NAS100` / `NQ` (Nasdaq 100), with cross-asset context (`DXY`, `US10Y`, `VIX`).
   - **Indian Indices & F&O:** `NIFTY`, `BANKNIFTY`, `FINNIFTY` (Spot, Futures, and Option Chain / PCR / Max Pain / IV / GEX analytics).
3. **Execution Mode for V1:** **Paper / Simulation + Pre-Trade Decision Cockpit** first; MT5 / Indian Broker execution adapters wired behind explicit **ARMED** safety locks once walk-forward & paper validation pass.
4. **Verified Local Toolchain:** `uv 0.13.13`, `Node v20.17.0`, `npm 11.12.0`, `Docker 29.10.1` (`astraquant_timescaledb` running on `5433`, so `AlphaTerminal` will bind `5434`).

---

## 9. Data Reality Check (Phase 0 Review, 2026-12-11)

The Phase 0 review found that several plan features have no adequate data source yet. These are hard constraints on Phases 1–4 until they're resolved:

| Plan feature | Current reality | Required before use |
| :--- | :--- | :--- |
| VWAP / Volume Profile / Delta on `NIFTY`, `BANKNIFTY`, `FINNIFTY` | Index spot has **no volume** (yfinance volume is 0 or synthetic). | Index **futures** OHLCV with volume from a broker API (Kite / Upstox / Dhan). |
| Option chain, PCR, Max Pain, IV, GEX | **No data source** at all. | Broker/NSE option-chain feed plus a stored history of daily snapshots. |
| Intraday NSE history for training | yfinance keeps only 60d of 15m and 730d of 1h. Merge-on-sync now accumulates it, but only going forward. | Broker historical intraday API. |
| Delta / CVD / absorption on `XAUUSD` | Tickstory M1 is a single price series with tick volume, so delta can only be **estimated** from bars. | Label as `*_proxy` features; real delta needs tick bid/ask data. |
| Spread-aware costs | No historical bid/ask; spread comes from a static `typical_spread_ticks`. | Tickstory bid+ask export or broker tick history; until then, apply stress multipliers in backtests. |
| `DXY` volume | Always 0 (index). | Use price-only features. |
| `US10Y` | Added (`^TNX`, 08:20–15:05 NY, no volume). | Done. |
| NSE lot sizes | Now stored with effective dates (`lot_size_on()`): NIFTY 75→65, BANKNIFTY →30, FINNIFTY 65→60 from 2025-12-30 (NSE circular, Oct 2025). Lookups before verified history raise an error. | Extend the history back before Nov 2024 if NSE backtests need it. |

**Data conventions now enforced** (see `backend/app/domain/sessions.py`):
- Intraday bars are labelled at their UTC open time, aligned to each instrument's session anchor (17:00 NY for gold/NQ/DXY, 09:15 IST for NSE).
- D1 bars are labelled by trading date at 00:00 UTC, and gold's trading day ends at 17:00 NY, so there are no Sunday stubs. A D1 bar is only usable after its session closes, so features must use `shift(1)`.
- Partial bars are never stored, whether from a live forming bar or from source data that ends mid-period.
- Every dataset stores a `_qa.json` report: gaps inside expected trading hours, coverage %, and price spikes. Phase 1+ features and backtests must exclude windows that span a reported gap. Known hole: XAUUSD **2020-12-16 16:12 → 2021-01-03 23:00 UTC** (missing from the source CSVs).
- Exchange holidays are not modelled yet, so holiday closures show up as gaps.
- Datasets are single-source: mixing sources (e.g. yfinance `GC=F` into Tickstory `XAUUSD`) is refused.

### Dataset sources (as of 2026-12-11)

| Symbol | Source | M1 coverage | Notes |
| :--- | :--- | :--- | :--- |
| `XAUUSD` | MT5 broker export (2021-06-28 →) + Tickstory backfill (2018 → 2021-06-28) | 2018-01 → 2026-12 | Splice validated: 1.58M overlap bars, median diff 0.9bp. Hole 2020-12-16 → 2021-01-03 remains. |
| `NAS100` | MT5 `USTEC` CFD | 2021-06-28 → 2026-12 | Cash-index CFD, not NQ futures. Broker session changed in 2023 (modelled as calendar eras). |
| `EURUSD`, `GBPUSD`, `BTCUSD` | MT5 exports | 2020/2021 → 2026-12 (GBPUSD ends 2025-12-31) | SMT / correlation context. EURUSD has bad ticks at the 2020 midnight rollover (flagged as spikes). |
| NSE indices, `DXY`, `VIX`, `US10Y` | yfinance (15m/1h/1d) | intraday: rolling 60d/730d, accumulating | |

MT5 exports are UTC (verified against Tickstory). Their `<SPREAD>` column is stored as `spread` in price units, but 0 means "not recorded" and coverage is patchy by year, so it can calibrate a cost model but cannot replace one.

### Phase 1 status (2026-12-11): built

Feature set `fs1.0` (`backend/app/features/`), stored at `data/features/symbol=/timeframe=/` with a manifest:

| Engine | Features |
| :--- | :--- |
| `regime` | Wilder ATR, ATR % and z-score, Garman-Klass vol, Kaufman efficiency ratio, rolling variance-ratio Hurst |
| `structure` | Confirmed swings (n=3, placed at the confirmation bar), BOS / CHoCH, trend state, premium/discount, distance to swings |
| `fvg` | New bull/bear FVGs (≥0.1 ATR), causal mitigation, distance to nearest unmitigated zone, in-zone flags |
| `liquidity` | Asia/London/NY AM ranges (NY) or 15-min opening range (NSE), published only after each session ends; PDH/PDL; sweeps |
| `auction` | Session VWAP with σ-bands, VWAP z-score; previous-day volume profile POC/VAH/VAL (tick volume for MT5 CFDs) |
| `cross_asset` | Rolling return correlation and SMT divergence (XAUUSD↔EURUSD, EURUSD↔GBPUSD) |
| HTF context | H1/H4 trend, premium/discount, Hurst, ER and D1 ATR/Hurst, joined from **completed** HTF bars only |
| `data_ok` | False within 48 bars after an unexpected data gap |

Zero lookahead is verified by prefix-invariance tests: features computed on truncated history match the full-history values exactly.

### Phase 2 status (2026-12-11): built — baseline results

The event-driven simulator (`backend/app/backtest/`) resolves fills on the M1 path with bid/ask (bars are bid), a stop-first rule when stop and target fall in the same bar, gap-through stop fills at the open, stop slippage (0.05 ATR), and round-turn commission. Strategies (`backend/app/strategies/zoo.py`): `sweep_fvg`, `sweep_fvg_htf`, `vwap_reversion`, `session_breakout`, `smt_sweep`. Run: `uv run python scripts/run_backtests.py`.

**Baseline finding (default params, no optimisation, 2018/2020/2021 → 2026):** every rule is net-negative after costs. Zero-cost expectancy is small but positive for trend-aligned setups:

| Setup | Net E (R) | Zero-cost E (R) |
| :--- | ---: | ---: |
| XAUUSD 15m `sweep_fvg_htf` | −0.011 | +0.064 |
| XAUUSD 5m `session_breakout` | −0.015 | +0.059 |
| NAS100 5m `session_breakout` | −0.010 | +0.058 |
| GBPUSD 5m `sweep_fvg_htf` | −0.105 | +0.065 |
| `vwap_reversion` (all markets) | −0.11 to −0.41 | ≈ 0 |

Implications: (1) on 5m, friction (0.04–0.2R) exceeds the raw edge; (2) the rules are useful as *candidate generators* for Phase 3 meta-labeling, which has to select a higher-quality subset; (3) prefer setups where friction is a small share of risk (wider structural stops, higher timeframes). We deliberately did **not** tune parameters on the full history, to avoid in-sample overfitting.

### Phase 3 status (2026-12-11): built — no model passes validation yet

Pipeline (`backend/app/ml/`, run `scripts/run_meta_labeling.py`):
- Every zoo candidate is simulated independently with full costs (triple-barrier label: stop/target/time).
- 60–63 scale-free features at the signal bar, plus signal geometry (risk in ATR, R:R, cost share), time of day and setup.
- Expanding purged walk-forward (6-month test blocks, ≥24-month training, purge on label exit + 1-day embargo), isotonic calibration on the last purged 25% of each training window.
- EV decision rule with no threshold tuning; LightGBM vs logistic-regression baseline; TreeSHAP attribution; Deflated Sharpe with 35 trials.
- Power check: on synthetic data the pipeline finds a planted edge (AUC > 0.65) and stays at AUC ≈ 0.5 on noise, so the negative results below are genuine.

| Job | OOS AUC (LR / LGBM) | OOS base E | LGBM selected, 1-position | DSR |
| :--- | :--- | ---: | :--- | ---: |
| XAUUSD 5m | 0.521 / 0.525 | −0.125R | 200 trades, +0.112R (+22R) | 0.24 |
| XAUUSD 15m | 0.517 / 0.503 | −0.083R | 410 trades, −0.099R | 0.00 |
| NAS100 5m | 0.553 / 0.540 | −0.061R | 882 trades, −0.019R | 0.01 |
| EURUSD 5m | 0.523 / 0.524 | −0.285R | 57 trades, −0.101R | 0.03 |
| GBPUSD 5m | 0.524 / 0.510 | −0.292R | 46 trades, −0.402R | 0.00 |

**Promotion gate** (stored in each model's `meta.json`): validated only if DSR ≥ 0.95, AUC ≥ 0.55 and sequential OOS expectancy > 0. Every model is currently **RESEARCH ONLY**. Phase 4 must not show an approval grade from an unvalidated model.

Research directions with a genuine prior (not yet tried, to avoid data-mining): structural stops on H1/H4 so friction is a smaller share of risk; limit entries at FVG/OB levels instead of market orders; volatility forecasting (well documented, predictable) for sizing and stop placement rather than direction; regime-conditional strategy selection. Every new variant counts toward the DSR trial total.

### Phase 4 status (2026-12-11): built

`POST /api/v1/pretrade/evaluate` (`backend/app/pretrade/`), live or historical replay (`at_utc`), optional manual `trade`:
1. **Hard checklist:** data integrity (no gap in 48 bars), feed freshness (live), spread / ATR, extreme volatility, daily loss limit. News blackout is reported as **SKIP** until a calendar is connected. Any FAIL → **BLOCKED**.
2. **Candidate:** the manual trade, or the zoo setup that fires on the bar.
3. **Counterfactual LONG / SHORT / WAIT:** each side is scored by empirical analogs, plus transparent support/conflict reasons and a structural invalidation level.
4. **Empirical analogs ("Model 4"):** the 100 nearest historical candidates (same side and setup, kNN on 14 standardised features), restricted to trades that **exited before the bar**, so replay is causal.
5. **Monte Carlo:** 5,000-path bootstrap of the analogs' cost-inclusive R outcomes: P(win), EV, quantiles, MAE p95, breakeven win rate, 100-trade risk of a 20% drawdown.
6. **Model votes:** analogs plus the LightGBM meta model, labelled with its promotion status. A note warns that its replay vote is in-sample.
7. **Sizing:** quarter-Kelly capped at max risk %, converted to units and lots; negative Kelly gives zero size.
8. **Grade and verdict:** BLOCKED / WAIT / RESEARCH_ONLY / APPROVED. APPROVED requires a model that passed the promotion gate, so no market can be approved today.

### Phase 5 status (2026-12-11): built (v0.5)

Next.js views: **/terminal** (market list; Lightweight Charts with VWAP, PDH/PDL and session levels, BOS/CHoCH and sweep markers with toggles, candidate entry/stop/target lines; pre-trade panel with verdict, checklist, LONG/SHORT/WAIT reasons, analogs, Monte Carlo, model votes and sizing; click any bar to replay the gate), **/backtest** (zoo baseline with zero-cost comparison), **/models** (walk-forward metrics, calibration, SHAP, folds, promotion status), **/data** (datasets and QA gap reports). Verified in headless Edge: all views render, click-to-replay works, browser console has no errors.

Not yet built: /journal, WebSocket live updates, FVG zone primitives on the chart, Monte Carlo fan chart.
