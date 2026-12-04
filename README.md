# Micro Nasdaq 4-Regime Specialists (`ibkr-mnq-regime-specialists`)

Standalone, zero-lookahead, backtest-to-live-parity intraday trading system for **Micro Nasdaq Futures (`MNQ`)** driven by `QQQ` 5-minute signals and a **strictly pre-open 4-regime volatility classifier** (computed from prior trading day close).

Every active specialist was selected via **Blind Walk-Forward Validation** (`Train: 2021–2023` → `6-month embargo` → `100% Untouched Blind Test: 2024–2026` Real `MNQ`) and **Stage-2 3×3 Fine Plateau-Center Mapping** (requiring `≥ 70%` blind plateau survival, positive **Profit Without Top 5 Trades** and **Profit Without Top 5% of Trades**, and both-directions rules).

---

## Pre-Open Volatility Regimes & Assigned Specialists (Wave 1 Active)

Forecast computed before 09:30 ET from prior-day `QQQ` daily range, 5-day average range (`r5`), 22-day average range (`r22`), and `^VIX` close (`HAR` model fitted 1999–2012, zero lookahead):

| Pre-Open Volatility Regime | Condition (Prior Day Close) | Active Specialist (Wave 1) | Entry Window / Flat Time | Fixed Bracket & Risk | Stage-2 Blind Proof (`2024–2026` Real `MNQ`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Low Volatility** | Forecast `< 1.15%` | **Session VWAP Trend Pullback Bounce** (`VWAPBounceBook`) | `10:00–11:30` / Flat `13:00` | `\$150` Stop Loss / `+\$200` Take Profit, max 1 trade/day, move ≥ 0.25% | `143/143` (100%) grid survival, `9/9` blind neighbors, 3/3 balanced green years |
| **2. Medium Volatility** | Forecast `1.15%–1.52%` | **Continuous SuperTrend(10, 2.0) + Session VWAP Breakout** (`STVWAPBook`) | `09:45–11:30` / Flat `13:00` | `\$275` Stop Loss / `+\$325` Take Profit, max 2 trades/day, stop-break prior H/L | `135/135` (100%) grid survival, `9/9` blind neighbors, **+\$7,771** blind, 3/3 even years (`+\$2.1k / +\$3.3k / +\$2.4k`) |
| **3. Cooling High Volatility** | Forecast `≥ 1.52%` & `r5 < r22` | **Nasdaq Pivot Reversal** (`PivotReversalBook`) | `09:35–11:30` / Flat `13:00` | `\$300` Stop Loss / `+\$200` Take Profit, gap skip 0.30% first-only, OR gate on | `134/134` (100%) grid survival, `42/42` cells PF 1.33–2.34, **+\$5,760** blind |
| **4. Expanding High Volatility** | Forecast `≥ 1.52%` & `r5 ≥ r22` | **Final-Hour Institutional Momentum** (`FinalHourBook`) *(+ optional Wave 3 `TrueRejectionBook`, disabled by default)* | `15:00` / Flat `15:50` | `\$250` Stop Loss (optional `+\$400` Take Profit cap), first-30m & day return agree ≥ 0.35% | `396/396` (100%) grid survival, `9/9` blind neighbors |

---

## Quick Start

```powershell
# 1. Run unit tests (parity, continuous SuperTrend warmup, bracket safety, regime routing)
pytest -q

# 2. Run end-to-end 4-regime FakeGateway parity self-test (verifies $0.00 live-vs-sim gap)
python -m runner.selftest

# 3. Run live-feed dry-run (NO orders sent; connects to IB Gateway client_id 105)
python -m runner.trader --dry-run

# 4. Run paper trading (IB Gateway port 4002, DU account)
python -m runner.trader --paper
```

> **Safety default:** `config/specialists.yaml` ships with `ib.allow_live: false` and `ib.account: ""`. Real-money execution requires explicitly passing `--live`, setting `ib.allow_live: true` locally (never committed), and confirming no conflicting intraday trader holds a position on the same margin account.
