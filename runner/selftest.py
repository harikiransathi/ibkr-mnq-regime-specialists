"""End-to-end 4-Regime FakeGateway Parity Self-Test.

Replays 4 complete sessions (one per volatility regime: Low, Medium, Cooling High, Expanding High)
through BOTH:
  1. `backtest.sim.replay_session()` (offline parity simulator), AND
  2. `runner.trader.SpecialistSession` + `runner.orders.OrderManager` + `runner.fakegw.FakeGateway`

Asserts:
  - Exact $0.00 P/L and trade-count parity between backtest and live execution plumbing on every regime.
  - Zero IBKR order-safety violations (no manual ocaGroup on children, transmit=True on stop edits).
  - Strict 1-contract position cap never exceeded.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from backtest.sim import build_books_for_regime, replay_session
from regime.vol_regime import RegimeSnapshot
from runner.fakegw import FakeGateway, FakeOrder
from runner.orders import OrderManager
from runner.trader import SpecialistSession, load_config
from strategies.books import Venue
from strategies.indicators import ContinuousEMA15m, ContinuousSuperTrend, floor_pivots, floor_pivots_v2


def _synthetic_session(kind: str) -> tuple[list[tuple], list[tuple], tuple[float, float, float]]:
    """Deterministic 78-bar (09:30..15:55) QQQ & MNQ 5m session engineered to trigger each regime specialist."""
    times = []
    h, m = 9, 30
    while h < 16:
        times.append(h * 100 + m)
        m += 5
        if m == 60:
            m = 0
            h += 1

    prev_hlc = (504.0, 496.0, 500.0)
    scale = 40.0  # QQQ 500 -> MNQ 20000
    sr, er = [], []

    for i, hm in enumerate(times):
        if kind == "low":
            # Rally +0.45% from 500 -> 502.25 by 10:00, then pull back to VWAP and bounce sharply
            if i < 6:
                o = 500.0 + i * 0.40
                c = o + 0.35
                hi, lo = c + 0.10, o - 0.05
            elif i == 6:  # 10:00 pullback touching VWAP and closing bullish above VWAP
                o = 501.30
                lo = 500.60
                c = 501.65
                hi = 501.80
            else:
                o = 501.65 + (i - 7) * 0.35
                c = o + 0.30
                hi, lo = c + 0.15, o - 0.10
        elif kind == "medium":
            # Steady uptrend above VWAP so ContinuousSuperTrend(+1) + VWAP triggers stop-break and hits +$325 TP
            o = 500.50 + i * 0.28
            c = o + 0.25
            hi, lo = c + 0.12, o - 0.06
        elif kind == "cooling_high":
            # Pivot at 500.0 (PP): close above 500.0 at 09:30, then reverse back below 500.0 at 09:35 -> SHORT
            if i == 0:
                o, hi, lo, c = 500.10, 500.80, 500.05, 500.60
            elif i == 1:
                o, hi, lo, c = 500.50, 500.60, 499.60, 499.70
            else:
                o = 499.60 - (i - 2) * 0.35
                c = o - 0.30
                hi, lo = o + 0.10, c - 0.15
        else:  # expanding_high
            # Strong +0.60% first 30m AND +0.90% day return at 14:55 -> Final-Hour LONG from 15:00 to 15:50
            if i < 6:
                o = 500.0 + i * 0.55
                c = o + 0.50
                hi, lo = c + 0.10, o - 0.05
            elif i < 65:
                o = 503.30 + (i - 6) * 0.03
                c = o + 0.03
                hi, lo = c + 0.10, o - 0.10
            else:
                o = 505.07 + (i - 65) * 0.45
                c = o + 0.40
                hi, lo = c + 0.15, o - 0.05

        sr.append((hm, round(o, 2), round(hi, 2), round(lo, 2), round(c, 2), 100000.0))
        er.append((hm, round(o * scale, 2), round(hi * scale, 2), round(lo * scale, 2), round(c * scale, 2), 1000.0))

    return sr, er, prev_hlc


def run_selftest(cfg_path: Path | None = None) -> dict[str, dict]:
    cfg_path = cfg_path or (Path(__file__).resolve().parents[1] / "config" / "specialists.yaml")
    cfg = load_config(cfg_path)
    sym = cfg["symbol"]
    venue = Venue(tick=float(sym["tick"]), pv=float(sym["point_value"]), fee_fixed=float(sym["commission_round_trip"]))

    regimes = [
        ("low", 0.95, 0.90, 1.00, 14.0),
        ("medium", 1.32, 1.25, 1.30, 17.5),
        ("cooling_high", 1.75, 1.60, 1.95, 22.0),
        ("expanding_high", 2.05, 2.20, 1.75, 26.0),
    ]
    results: dict[str, dict] = {}

    for reg, fc, r5, r22, vix in regimes:
        day = "2026-10-15"
        sr, er, prev_hlc = _synthetic_session(reg)
        levels = floor_pivots(*prev_hlc, extended=False)
        v2_levels = floor_pivots_v2(*prev_hlc, extended=False)
        prev_close = prev_hlc[2]

        # Seed identical ContinuousSuperTrend & ContinuousEMA15m warmup bars for both simulator and FakeGateway
        warmup_bars = [(930 + i * 5, 495.0 + i * 0.2, 495.4 + i * 0.2, 494.9 + i * 0.2, 495.3 + i * 0.2, 10000.0) for i in range(20)]
        st_sim = ContinuousSuperTrend(10, 2.0)
        st_sim.seed_history(warmup_bars)
        st_gw = ContinuousSuperTrend(10, 2.0)
        st_gw.seed_history(warmup_bars)
        ema_sim = ContinuousEMA15m(20)
        ema_sim.seed_history(warmup_bars)
        ema_gw = ContinuousEMA15m(20)
        ema_gw.seed_history(warmup_bars)

        # 1. Run offline parity simulator
        sim_books = build_books_for_regime(cfg, day, reg, levels, prev_close, st_state=st_sim, v2_levels=v2_levels, ema15_state=ema_sim)
        sim_trades = replay_session(sim_books, er, sr, max_open_contracts=1, enforce_limit_cap=True)

        # 2. Run live Trader Session + OrderManager + FakeGateway
        gw = FakeGateway(venue=venue, enforce_limit_cap=True)
        om = OrderManager(ib=gw, contract=object(), venue=venue, account="DU_TEST", dry_run=False, max_daily_orders=200)
        gw_books = build_books_for_regime(cfg, day, reg, levels, prev_close, st_state=st_gw, v2_levels=v2_levels, ema15_state=ema_gw)
        snap = RegimeSnapshot(day, "2026-10-14", fc, r5, r22, vix, expanding=(r5 >= r22), regime=reg)
        sess = SpecialistSession(cfg, day, snap, om, gw_books, notifier=None, state_dir=None)
        gw.fill_callback = sess.on_fill

        with patch("runner.orders.OrderManager._new_order", side_effect=lambda action, qty, otype, **kw: FakeOrder(action=action, totalQuantity=qty, orderType=otype, **kw)):
            for k in range(len(er)):
                gw.process_bar(k, er[k])
                sess.on_bar_close(sr[k], er[k])
                gw.flush_flattens_at_close(k, er[k])
                assert sess.open_contracts() <= 1, f"{reg} bar {k}: max_open_contracts breached!"
            sess.flatten_all("eod")
            gw.flush_flattens_at_close(len(er) - 1, er[-1])

        gw_trades = [tr for b in gw_books for tr in b.trades]
        sim_pnl = round(sum(t["pnl"] for t in sim_trades), 2)
        gw_pnl = round(sum(t["pnl"] for t in gw_trades), 2)

        assert not gw.safety_violations, f"{reg} IBKR safety violations: {gw.safety_violations}"
        assert len(sim_trades) > 0, f"{reg} expected at least 1 trade in selftest"
        assert len(sim_trades) == len(gw_trades), f"{reg} trade count mismatch: sim={len(sim_trades)} vs gw={len(gw_trades)}"
        assert abs(sim_pnl - gw_pnl) < 0.01, f"{reg} P/L mismatch: sim={sim_pnl} vs gw={gw_pnl}"

        results[reg] = {
            "active_books": [b.name for b in gw_books],
            "trades": len(gw_trades),
            "sim_pnl": sim_pnl,
            "gw_pnl": gw_pnl,
            "diff": round(gw_pnl - sim_pnl, 4),
            "safety_violations": len(gw.safety_violations),
        }
        print(
            f"[PASS] {reg:14s} | books={results[reg]['active_books']} | "
            f"trades={len(gw_trades)} | sim=${sim_pnl:+.2f} == gw=${gw_pnl:+.2f} | diff=$0.00 | safety_ok"
        )

    return results


if __name__ == "__main__":
    run_selftest()
    print("\nALL 4 REGIME FAKE-GATEWAY PARITY SELFTESTS PASSED ($0.00 DIFF).")
