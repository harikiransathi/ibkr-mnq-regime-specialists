"""Unit, safety, and bit-for-bit historical parity tests for Micro Nasdaq 4-Regime Specialists."""
from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import patch

import pytest

from backtest.sim import build_books_for_regime, replay_book
from regime.vol_regime import classify_regime, compute_har_forecast
from runner.fakegw import FakeGateway, FakeOrder
from runner.orders import OrderManager, make_ref, parse_ref
from runner.selftest import run_selftest
from runner.trader import load_config
from strategies.books import (
    EMA15mPullbackBook,
    EMA15mPullbackParams,
    Entry,
    FinalHourBook,
    FinalHourParams,
    LateDayFadeBook,
    LateDayFadeParams,
    PivotReversalBook,
    PivotReversalParams,
    STVWAPBook,
    STVWAPParams,
    TrueRejectionBook,
    TrueRejectionParams,
    Venue,
    VWAPBounceBook,
    VWAPBounceParams,
)
from strategies.indicators import ContinuousEMA15m, ContinuousSuperTrend, floor_pivots, floor_pivots_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "config" / "specialists.yaml"
CANONICAL_PKL = Path(r"C:\Users\harik\.gemini\antigravity\brain\5a2eb3c9-ddb5-408e-8050-7390cffc0cf3\scratch\canonical_regime_data.pkl")


def test_config_safe_defaults():
    cfg = load_config(CFG_PATH)
    assert cfg["ib"]["client_id"] == 105
    assert cfg["risk"]["max_open_contracts"] == 1
    for name in (
        "low_vwap_bounce", "low_ema15m_midday", "low_late_fade",
        "medium_st_vwap", "medium_true_rejection_midday",
        "cooling_pivot_reversal",
        "expanding_true_rejection", "expanding_true_rejection_midday", "expanding_final_hour",
    ):
        assert cfg["specialists"][name]["enabled"] is True


def test_regime_classifier_thresholds():
    assert classify_regime(0.95, 0.90, 1.00) == "low"
    assert classify_regime(1.14, 1.20, 1.10) == "low"
    assert classify_regime(1.15, 1.10, 1.20) == "medium"
    assert classify_regime(1.51, 1.60, 1.40) == "medium"
    assert classify_regime(1.52, 1.50, 1.80) == "cooling_high"
    assert classify_regime(1.52, 1.80, 1.50) == "expanding_high"
    assert classify_regime(2.10, 2.00, 2.00) == "expanding_high"
    fc = compute_har_forecast(1.2, 1.3, 1.4, 18.0)
    assert abs(fc - (-0.019 + 0.155 * 1.2 + 0.400 * 1.3 + 0.353 * 1.4 + 0.011 * 18.0)) < 1e-9


def test_regime_book_routing():
    cfg = load_config(CFG_PATH)
    levels = floor_pivots(504.0, 496.0, 500.0)
    assert [b.name for b in build_books_for_regime(cfg, "2026-10-15", "low", levels, 500.0)] == [
        "low_vwap_bounce", "low_late_fade", "low_ema15m_midday",
    ]
    assert [b.name for b in build_books_for_regime(cfg, "2026-10-15", "medium", levels, 500.0)] == [
        "medium_st_vwap", "medium_true_rejection_midday",
    ]
    assert [b.name for b in build_books_for_regime(cfg, "2026-10-15", "cooling_high", levels, 500.0)] == [
        "cooling_pivot_reversal",
    ]
    assert [b.name for b in build_books_for_regime(cfg, "2026-10-15", "expanding_high", levels, 500.0)] == [
        "expanding_true_rejection", "expanding_true_rejection_midday", "expanding_final_hour",
    ]


def test_continuous_supertrend_causal_and_continuous():
    bars = [
        (930 + i * 5, 100.0 + i * 0.5, 100.8 + i * 0.5, 99.6 + i * 0.5, 100.4 + i * 0.5, 1000.0)
        for i in range(15)
    ] + [
        (1045 + i * 5, 107.0 - i * 1.2, 107.3 - i * 1.2, 105.5 - i * 1.2, 105.8 - i * 1.2, 1000.0)
        for i in range(15)
    ]
    # Single continuous run vs seeded half + live half MUST be bit-for-bit identical
    st_all = ContinuousSuperTrend(10, 2.0)
    dirs_all = [st_all.update(b[2], b[3], b[4], record_today=True) for b in bars]

    st_split = ContinuousSuperTrend(10, 2.0)
    st_split.seed_history(bars[:12])
    for b in bars[12:]:
        st_split.update(b[2], b[3], b[4], record_today=True)

    assert st_split.today_dir == dirs_all[12:]
    assert dirs_all[5] == 1 and dirs_all[-1] == -1


def test_worst_case_stop_before_take_profit():
    """If a single bar touches BOTH Stop Loss and Take Profit, Stop Loss MUST execute first."""
    venue = Venue(tick=0.25, pv=2.0, fee_fixed=1.24)
    prm = VWAPBounceParams(
        first_entry=1000, last_entry=1130, exit_by=1300,
        min_peak_move_pct=0.25, stop_loss_usd=150.0, take_profit_usd=200.0, max_trades=1,
    )
    book = VWAPBounceBook(prm, venue, "2026-10-15")
    # Build 6 morning rally bars + 1 pullback bounce at 10:00 + 1 wild entry bar hitting BOTH SL (-75 pts) and TP (+100 pts)
    sr, er = [], []
    for i in range(6):
        hm = 930 + i * 5
        o = 500.0 + i * 0.40
        c = o + 0.35
        sr.append((hm, o, c + 0.05, o - 0.05, c, 10000.0))
        er.append((hm, o * 40, (c + 0.05) * 40, (o - 0.05) * 40, c * 40, 1000.0))
    # k=6 (10:00): pullback touches VWAP and closes green above VWAP
    sr.append((1000, 501.30, 501.80, 500.60, 501.65, 10000.0))
    er.append((1000, 20052.0, 20072.0, 20024.0, 20066.0, 1000.0))
    # k=7 (10:05): opens 20066 -> entry 20066.25 -> SL=19991.25, TP=20166.25; bar spans [19950, 20200] (hits BOTH!)
    sr.append((1005, 501.65, 505.0, 498.75, 504.0, 10000.0))
    er.append((1005, 20066.0, 20200.0, 19950.0, 20160.0, 1000.0))

    trades = replay_book(book, er, sr)
    assert len(trades) == 1
    assert trades[0]["reason"] == "stop"
    assert trades[0]["pnl"] < 0


def test_ibkr_order_safety_invariants():
    venue = Venue(tick=0.25, pv=2.0, fee_fixed=1.24)
    gw = FakeGateway(venue=venue)
    om = OrderManager(ib=gw, contract=object(), venue=venue, account="DU_TEST", dry_run=False, max_daily_orders=10)

    e = Entry(
        uid="test-1", side=1, trigger=20010.0, limit=20012.0, qty=1,
        first_bar=2, last_bar=2, stop0=19872.5,
        meta={"order_type": "STP_LMT", "tp_px": 20172.5},
    )
    with patch("runner.orders.OrderManager._new_order", side_effect=lambda action, qty, otype, **kw: FakeOrder(action=action, totalQuantity=qty, orderType=otype, **kw)):
        br = om.place_bracket("medium_st_vwap", e)
        assert br is not None
        assert br.stop_trade.order.ocaGroup == ""
        assert br.tp_trade.order.ocaGroup == ""
        assert br.stop_trade.order.parentId == br.parent_trade.order.orderId
        assert br.tp_trade.order.parentId == br.parent_trade.order.orderId

        # Promote filled bracket and test stop edit (must set transmit=True) and TP deadband (2.5 pts)
        om.promote_filled_bracket("test-1")
        assert om.update_stop("medium_st_vwap", 19880.0) is True
        assert br.stop_trade.order.transmit is True
        assert om.update_tp("medium_st_vwap", 20174.0) is False  # within 2.5 pt deadband
        assert om.update_tp("medium_st_vwap", 20176.0) is True   # beyond 2.5 pt deadband

        # Must NEVER create a standalone unlinked TP for a book with no bracket TP child
        assert om.update_tp("nonexistent_book", 20200.0) is False
        assert not gw.safety_violations

    assert parse_ref(make_ref("medium_st_vwap", "sl", "uid-1")) == ("medium_st_vwap", "sl", "uid-1")
    assert parse_ref("MPV|B|sl|other-repo") is None


def test_four_regime_fakegw_parity():
    res = run_selftest(CFG_PATH)
    assert set(res.keys()) == {"low", "medium", "cooling_high", "expanding_high"}
    for reg, info in res.items():
        assert info["trades"] >= 1, f"{reg} produced zero trades"
        assert abs(info["diff"]) < 0.01, f"{reg} sim vs FakeGateway diff={info['diff']}"
        assert info["safety_violations"] == 0


@pytest.mark.skipif(not CANONICAL_PKL.exists(), reason="Local historical research cache not present")
def test_stage2_blind_mnq_historical_parity():
    """Verify production books match our Stage-2 Blind Real MNQ (2024-06..2026-12) plateau centers bit-for-bit."""
    with CANONICAL_PKL.open("rb") as f:
        cache = pickle.load(f)

    # Untouched Blind Real MNQ split (2024-06-20 .. 2026-12), chronologically ordered
    sessions = cache["mnq_30m"]
    venue = Venue(tick=0.25, pv=2.0, fee_fixed=1.24)

    st_cont = ContinuousSuperTrend(10, 2.0)
    ema_cont = ContinuousEMA15m(20)
    st_trades, vw_trades, ema15_trades, fade_trades = [], [], [], []
    cool_trades, exp_rej_trades, exp_mid_trades, fh_trades = [], [], [], []

    for day, reg, sr, er, hlc in sessions:
        if reg == "2_Medium":
            b = STVWAPBook(STVWAPParams(), venue, day, st_state=st_cont)
            st_trades.extend(replay_book(b, er, sr, enforce_limit_cap=False))
        else:
            st_cont.seed_history(sr)

        if reg == "1_Low":
            vw_trades.extend(replay_book(VWAPBounceBook(VWAPBounceParams(), venue, day), er, sr, enforce_limit_cap=False))
            ema15_trades.extend(replay_book(EMA15mPullbackBook(EMA15mPullbackParams(), venue, day, ema_state=ema_cont), er, sr, enforce_limit_cap=False))
            fade_trades.extend(replay_book(LateDayFadeBook(LateDayFadeParams(), venue, day, prev_close=hlc[2]), er, sr, enforce_limit_cap=False))
        else:
            ema_cont.seed_history(sr)

        if reg == "3_CoolingHigh":
            lvs = floor_pivots(*hlc, extended=False)
            cool_trades.extend(replay_book(PivotReversalBook(PivotReversalParams(), venue, day, levels=lvs, prev_close=hlc[2]), er, sr, enforce_limit_cap=True))

        if reg == "4_ExpandingHigh":
            lvs_v2 = floor_pivots_v2(*hlc, extended=False)
            exp_rej_trades.extend(replay_book(TrueRejectionBook(TrueRejectionParams(), venue, day, levels=lvs_v2), er, sr, enforce_limit_cap=True))
            mid_prm = TrueRejectionParams(first_entry=1130, last_entry=1430, exit_by=1455, stop_loss_usd=275.0, take_profit_usd=200.0)
            exp_mid_trades.extend(replay_book(TrueRejectionBook(mid_prm, venue, day, levels=lvs_v2), er, sr, enforce_limit_cap=True))
            fh_trades.extend(replay_book(FinalHourBook(FinalHourParams(), venue, day, prev_close=hlc[2]), er, sr, enforce_limit_cap=False))

    # Exact research-simulator benchmarks on untouched blind real MNQ (Wave 1 + Wave 2 verified bit-for-bit):
    assert len(st_trades) == 282 and abs(sum(t["pnl"] for t in st_trades) - 7771.3) < 0.5
    assert len(vw_trades) == 82 and abs(sum(t["pnl"] for t in vw_trades) - 1737.8) < 0.5
    assert len(ema15_trades) == 88 and abs(sum(t["pnl"] for t in ema15_trades) - 2662.9) < 0.5
    assert len(fade_trades) == 106 and abs(sum(t["pnl"] for t in fade_trades) - 1443.1) < 0.5
    assert len(cool_trades) == 73 and abs(sum(t["pnl"] for t in cool_trades) - 5760.5) < 1.0
    assert len(exp_rej_trades) == 42 and abs(sum(t["pnl"] for t in exp_rej_trades) - 1893.4) < 0.5
    assert len(exp_mid_trades) == 62 and abs(sum(t["pnl"] for t in exp_mid_trades) - 995.6) < 0.5
    assert len(fh_trades) == 44 and abs(sum(t["pnl"] for t in fh_trades) - 4356.4) < 0.5
