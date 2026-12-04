# Agent Handoff & Architecture Guide — Micro Nasdaq 4-Regime Specialists

This document is the complete, self-contained technical handoff for any engineer or AI coding agent picking up `ibkr-mnq-regime-specialists` on another machine or workspace. It documents **why** every decision was made, **how** every component works, **what guardrails are mandatory**, and **how to operate, test, and extend** the system safely.

---

## 1. Core Thesis & Non-Negotiable Design Rules

1. **Instrument Focus:** **Micro Nasdaq Futures (`MNQ`) only** (signal computed on `QQQ` 5-minute Regular Trading Hours bars `09:30–15:55 ET`; execution on front-month CME `MNQ`, point value `\$2.00/pt`, tick `0.25`, round-trip commission `\$1.24`). Micro S&P 500 Futures (`MES`) was permanently dropped from intraday research after failing blind walk-forward validation (`-\$416`).
2. **Pre-Open 4-Regime Specialist Design (Zero Lookahead):** No single strategy works in all volatility regimes. Every morning before `09:30 ET`, the runner classifies today into one of **4 Volatility Regimes** using strictly prior-day completed `QQQ` daily OHLC + `^VIX` close via the out-of-sample 1999–2012 HAR range forecast model (`regime/vol_regime.py`):
   $$\text{forecast\_pct} = -0.019 + 0.155 \cdot \text{range}_1 + 0.400 \cdot \text{range}_5 + 0.353 \cdot \text{range}_{22} + 0.011 \cdot \text{VIX}$$
   - **Low Volatility (`low`):** `forecast_pct < 1.15%`
   - **Medium Volatility (`medium`):** `1.15% <= forecast_pct < 1.52%`
   - **Cooling High Volatility (`cooling_high`):** `forecast_pct >= 1.52%` AND `r5_pct < r22_pct`
   - **Expanding High Volatility (`expanding_high`):** `forecast_pct >= 1.52%` AND `r5_pct >= r22_pct`
3. **Mandatory Blind Walk-Forward Validation (Before Promoting Any Change):**
   - Never tune or promote any rule from a full-sample backtest alone.
   - Always use a strict temporal split: **Train/Selection Window (`2021–2023`, `QQQ×41`) → 6-month Embargo (`2024-01..2024-06`) → 100% Untouched Blind Real MNQ Test Window (`2024-06..2026-12`, 593 sessions)**.
   - Select **3×3 Stop Loss × Take Profit Plateau Centers** strictly on Training data, then verify **≥ 70% neighborhood survival**, positive **Profit Without Top 5 Trades**, and positive **Profit Without Top 5% of Trades** on the blind window.
4. **Backtest–Live Parity (Zero Lookahead & Bar-Printable Fills):**
   - The **exact same `SpecialistBook` classes** in `strategies/books.py` drive both `backtest/sim.py` and `runner/trader.py`.
   - Every fill and exit is clamped to `[bar_low, bar_high]`.
   - **Worst-case intrabar ordering:** Stop Loss is ALWAYS checked BEFORE Take Profit on every bar (including the entry bar). Passive resting limit orders (`RESTING_LMT`) never allow same-bar Take Profit.
   - Fixed Stop Loss / Take Profit brackets beat ATR/SuperTrend trailing stops and breakeven stops across every tested family (trailing stops failed anti-skew checks; breakeven at `+\$100` choked blind win rate).

---

## 2. Active Wave 1 + Wave 2 Specialist Roster (9 Specialists Across 4 Regimes)

Only the specialists matching today's pre-open volatility regime are activated, sharing a strict **`max_open_contracts: 1`** cap and **`\$900` daily loss limit**:

| Pre-Open Regime | Priority | Specialist (`config/specialists.yaml`) | Entry Window → Flatten | Order Type | Stop Loss / Take Profit | Blind Real MNQ Benchmark (`2024-06..2026-12`) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Low Volatility** (`< 1.15%`) | 1 | `low_vwap_bounce` (**Session VWAP Trend Pullback Bounce**) | `10:00–11:30 → 13:00` | Marketable `LMT` | `\$150` / `\$200` | `82` trades, `+\$1,738` (`143/143` grid survival) |
| **Low Volatility** | 2 | `low_late_fade` (**Late-Day Mean-Reversion Fade**, `≥ 0.25%`) | `14:00 → 15:55` | Marketable `LMT` | `\$175` / `\$125` | `106` trades, `+\$1,443` (`137/137` grid survival) |
| **Low Volatility** | 3 | `low_ema15m_midday` (**15-Min EMA20 Pullback Resting Limit**) | `11:30–14:30 → 15:00` *(STRICT!)* | Passive `RESTING_LMT` | `\$300` / `\$450` | `88` trades, `+\$2,663` (`98/98` grid survival) |
| **Medium Volatility** (`1.15%–1.52%`) | 1 | `medium_st_vwap` (**Continuous `SuperTrend(10, 2.0)` + Session VWAP**) | `09:45–11:30 → 13:00` | `STP LMT` (prior bar H/L) | `\$275` / `\$325` | `282` trades, `+\$7,771` (`135/135` grid survival, 3/3 even years) |
| **Medium Volatility** | 2 | `medium_true_rejection_midday` (**True Failed-Breakout Rejection**, `gap=until_loss`) | `11:30–14:30 → 15:00` | `STP LMT` | `\$150` / `\$150` | `65–66` trades, `+\$1,725–\$1,853` (`40/40` grid survival, 3/3 green years) |
| **Cooling High Volatility** (`≥ 1.52%`, cooling) | 1 | `cooling_pivot_reversal` (**Nasdaq Pivot Reversal**, OR Gate On, `0.30%` first-only gap) | `09:35–11:30 → 13:00` | `STP LMT` | `\$300` cap (`2.5×ATR`) / `\$200` | `73` trades, `+\$5,760` (`134/134` grid survival, PF `2.29`) |
| **Expanding High Volatility** (`≥ 1.52%`, expanding) | 1 | `expanding_true_rejection` (**True Failed-Breakout Rejection Morning**) | `09:35–10:15 → 13:00` | `STP LMT` | `\$250` / `\$275` | `42` trades, `+\$1,893` (`137/137` grid survival) |
| **Expanding High Volatility** | 2 | `expanding_true_rejection_midday` (**True Failed-Breakout Rejection Midday**) | `11:30–14:30 → 14:55` | `STP LMT` | `\$275` / `\$200` | `62` trades, `+\$996` (`105/106` grid survival, 3/3 green years) |
| **Expanding High Volatility** | 3 | `expanding_final_hour` (**Final-Hour Institutional Momentum**, `≥ 0.35%`) | `15:00 → 15:50` | Marketable `LMT` | `\$250` / none | `44` trades, `+\$4,356` (`396/396` grid survival) |

### Combined Untouched Blind Portfolio (`2024-06..2026-12`, Strict 1-Contract Cap + Realistic 2-Point Live Limit Cap)
- **Trades:** `767` | **Win Rate:** `59.1%` | **Longest Losing Streak:** `6` | **Profit Factor:** `1.54`
- **Net Profit:** `+\$27,095` | **Profit Without Top 5 Trades:** `+\$24,196` | **Profit Without Top 5% of Trades:** `+\$12,884`
- **Average Monthly Profit:** `+\$874/month` | **Median Monthly Profit:** `+\$815/month` | **Worst Month:** `-\$686`
- **Maximum Drawdown:** `-\$1,838` | **Monthly Sharpe Ratio:** `2.82`
- **Year-by-Year Profit:** `2024` (half-year) `+\$4,948` | `2025` `+\$12,805` | `2026` `+\$9,343` (**3/3 strong green years**)

---

## 3. Repository Map & Key Implementation Details

```text
ibkr-mnq-regime-specialists/
├── config/
│   ├── specialists.yaml        # All 9 specialist parameters & risk caps (git MUST keep allow_live: false, account: "")
│   └── secrets.yaml            # LOCAL ONLY (gitignored): telegram.bot_token & telegram.chat_id
├── regime/
│   └── vol_regime.py           # Pre-open HAR volatility classifier (QQQ + ^VIX prior-day closes)
├── strategies/
│   ├── indicators.py           # Bars (VWAP + ATR), ContinuousSuperTrend, ContinuousEMA15m, floor_pivots, floor_pivots_v2
│   └── books.py                # All 6 SpecialistBook classes (VWAPBounce, STVWAP, PivotReversal, FinalHour, TrueRejection, EMA15mPullback, LateDayFade)
├── backtest/
│   └── sim.py                  # Exact bar-printable parity simulator + build_books_for_regime() factory
├── runner/
│   ├── orders.py               # IBKR OrderManager with MNS| orderRef namespace & IBKR bracket safety invariants
│   ├── notify.py               # Optional Telegram alert sender
│   ├── trader.py               # Live / Paper / Dry-Run IBKR session runner (client_id: 105)
│   ├── fakegw.py               # In-memory IBKR Gateway mock enforcing bracket safety & auto-OCA
│   └── selftest.py             # 4-regime end-to-end parity self-test (asserts $0.00 diff vs backtest/sim.py)
├── tests/
│   └── test_specialists_parity.py  # 8-test pytest suite (config, routing, indicators, SL>TP, IBKR safety, FakeGW, historical parity)
└── state/                      # LOCAL ONLY (gitignored): events_YYYY-MM-DD.jsonl session journals
```

### Critical Subtle Details (DO NOT BREAK!)
1. **Continuous Warmup (`6 D` of prior 5m RTH bars strictly `< today`):**
   - Both `ContinuousSuperTrend(10, 2.0)` and `ContinuousEMA15m(20)` MUST be seeded on prior completed trading sessions and NEVER reset at `09:30 ET` (only their `today_*` per-day arrays reset each morning).
2. **Floor Pivots Split:**
   - `PivotReversalBook` (`cooling_pivot_reversal`) uses standard 7-level `floor_pivots()` (`S3, S2, S1, PP, R1, R2, R3`).
   - `TrueRejectionBook` uses inner-band `floor_pivots_v2()` (`pp - 2*(h-pp)` instead of outer `S3/R3`), preventing catastrophic knife-catching on extreme outer breakouts.
3. **`low_ema15m_midday` Exit Time (`15:00 ET`):**
   - Never extend `exit_by` to `15:45` — Stage-2 mapping proved holding past `15:00` degrades edge sharply.
   - `low_late_fade` has `priority: 2` (higher than `low_ema15m_midday` `priority: 3`) so the `13:55` signal bar is never blocked by an unfilled resting limit.
4. **IBKR Order-Safety Invariants (`runner/orders.py`):**
   - **Never set manual `ocaGroup`** on 3-leg bracket children (`parentId != 0`) — IBKR auto-links siblings internally; manual `ocaGroup` causes `Error 10326`.
   - **Always set `order.transmit = True`** on stop/TP modifications.
   - **Never place standalone unlinked TP orders** (`update_tp` refuses if no linked bracket TP child exists).
   - **Force re-center TP once on entry fill** (`update_tp(..., force=True)`) so live TP matches backtest fill-centered TP; `2.5 pt` deadband applies to all later revisions.
   - **`max_daily_orders: 200`** so 5-minute resting limit refreshes on Low Volatility days never trip the daily order circuit breaker.
   - **Dedicated Client ID `105`** and `orderRef` prefix `MNS|...|...|...` (separate from `ibkr-pivot-live` client `101` / `MPV|...` and `ibkr-swing-alerts` client `99`).

---

## 4. Operations, Testing & Git Guardrails

### Running Locally
```powershell
# 1. Run full unit + parity + FakeGateway test suite (8/8 must pass)
python -m pytest -v -p no:cacheprovider
python -m runner.selftest

# 2. Dry-run (connects to IBKR for live bars, logs orders without sending)
python -m runner.trader --dry-run

# 3. Paper trading (IBKR Paper Gateway port 4002)
python -m runner.trader --paper

# 4. Live trading (IBKR Live Gateway port 4001; requires local allow_live: true & pinned account)
python -m runner.trader --live
```

### Windows Task Scheduler (Trading Machine)
- Active weekday task: **`\IBKR MNQ Regime Specialists weekday 924`** (`09:24 AM ET`, Mon–Fri, `python.exe -u -m runner.trader --live`, working dir `c:\My Data\Code\ibkr-mnq-regime-specialists`).
- Superseded task: `\IBKR Pivot live ABC weekday 924` (disabled `2026-12-04`; never run simultaneously on the same 1-contract margin account).

### Mandatory Git Commit Guardrail
Before EVERY `git commit` / `git push`:
1. Temporarily set `allow_live: false` and `account: ""` in `config/specialists.yaml`.
2. Verify `git diff --cached` contains **zero** account numbers, tokens, `allow_live: true`, or AI co-author trailers.
3. Commit and push to `origin main` (`github.com/harikiransathi/ibkr-mnq-regime-specialists`, personal GitHub account `harikiransathi`).
4. **Immediately restore** local `allow_live: true` and the pinned account in `config/specialists.yaml` so scheduled `--live` runs keep working!

---

## 5. Future Work / Next Ideas for Continuing Agents
1. **Live Fill Slippage Audit:** After 30 live sessions, compare `state/events_YYYY-MM-DD.jsonl` fills against `backtest/sim.py` replay on the exact same IBKR 5-minute bars to measure actual live vs simulated slippage (especially on `RESTING_LMT` and `STP LMT`).
2. **Cooling High Midday/Final-Hour Specialist:** Cooling High Volatility currently has only 1 morning specialist (`cooling_pivot_reversal`). Any new midday/final-hour candidate MUST pass the full `2021–2023` Train → `2024–2026` Blind 3×3 plateau protocol before adding.
3. **Resilience / Auto-Reconnect Supervisor:** Consider wrapping `runner.trader` in a lightweight supervisor script (similar to `ibkr-pivot-live`'s `live.supervisor`) that retries connection if IBKR Gateway is started a few minutes after `09:24 AM ET`.
