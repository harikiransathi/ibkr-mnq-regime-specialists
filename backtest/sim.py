"""Exact bar-printable parity simulator for Micro Nasdaq 4-Regime Specialists.

Drives the EXACT same `SpecialistBook` state machines used by `runner/trader.py`:
  - Zero lookahead: indicators update only on completed bar closes.
  - Bar-printable fills: every entry and exit price is clamped to `[bar_low, bar_high]`.
  - Worst-case intrabar ordering: Stop Loss is ALWAYS checked BEFORE Take Profit on every bar,
    including the entry bar itself.
  - Realistic friction: 1 tick adverse slippage on market/stop fills and round-trip commission.
"""
from __future__ import annotations

from typing import Any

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
    SpecialistBook,
    STVWAPBook,
    STVWAPParams,
    TrueRejectionBook,
    TrueRejectionParams,
    Venue,
    VWAPBounceBook,
    VWAPBounceParams,
)
from strategies.indicators import ContinuousEMA15m, ContinuousSuperTrend


def build_books_for_regime(
    cfg: dict[str, Any],
    day: str,
    regime: str,
    levels: list[float],
    prev_close: float,
    st_state: ContinuousSuperTrend | None = None,
    v2_levels: list[float] | None = None,
    ema15_state: ContinuousEMA15m | None = None,
) -> list[SpecialistBook]:
    """Instantiate ONLY the enabled specialist books assigned to `regime`, ordered by priority."""
    sym = cfg["symbol"]
    venue = Venue(
        tick=float(sym.get("tick", 0.25)),
        pv=float(sym.get("point_value", 2.0)),
        fee_fixed=float(sym.get("commission_round_trip", 1.24)),
    )
    specs = cfg.get("specialists", {})
    out: list[tuple[int, SpecialistBook]] = []

    for name, sc in specs.items():
        if not sc.get("enabled", False):
            continue
        if sc.get("regime") != regime:
            continue
        prio = int(sc.get("priority", 10))
        qty = int(sc.get("qty", 1))

        if name == "low_vwap_bounce" or sc.get("kind") == "vwap_bounce":
            prm = VWAPBounceParams(
                first_entry=int(sc.get("first_entry", 1000)),
                last_entry=int(sc.get("last_entry", 1130)),
                exit_by=int(sc.get("exit_by", 1300)),
                min_peak_move_pct=float(sc.get("min_peak_move_pct", 0.25)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 150.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 200.0)),
                max_trades=int(sc.get("max_trades", 1)),
                limit_offset_pts=float(sc.get("limit_offset_pts", 2.0)),
            )
            out.append((prio, VWAPBounceBook(prm, venue, day, name=name, qty=qty)))

        elif name == "medium_st_vwap" or sc.get("kind") == "st_vwap":
            prm = STVWAPParams(
                st_period=int(sc.get("st_period", 10)),
                st_multiplier=float(sc.get("st_multiplier", 2.0)),
                first_entry=int(sc.get("first_entry", 945)),
                last_entry=int(sc.get("last_entry", 1130)),
                exit_by=int(sc.get("exit_by", 1300)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 275.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 325.0)),
                max_trades=int(sc.get("max_trades", 2)),
                stop_limit_offset_pts=float(sc.get("stop_limit_offset_pts", 2.0)),
            )
            out.append((prio, STVWAPBook(prm, venue, day, st_state=st_state, name=name, qty=qty)))

        elif name == "cooling_pivot_reversal" or sc.get("kind") == "pivot_reversal":
            prm = PivotReversalParams(
                first_entry=int(sc.get("first_entry", 935)),
                last_entry=int(sc.get("last_entry", 1130)),
                exit_by=int(sc.get("exit_by", 1300)),
                buffer_pts=float(sc.get("buffer_pts", 2.0)),
                limit_offset_pts=float(sc.get("limit_offset_pts", 2.0)),
                stop_atr=float(sc.get("stop_atr", 2.5)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 300.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 200.0)),
                max_trades=int(sc.get("max_trades", 4)),
                max_losses=int(sc.get("max_losses", 2)),
                skip_with_gap_pct=float(sc.get("skip_with_gap_pct", 0.30)),
                skip_with_gap_first_only=bool(sc.get("skip_with_gap_first_only", True)),
                or_gate=bool(sc.get("or_gate", True)),
            )
            out.append((prio, PivotReversalBook(prm, venue, day, levels=levels, prev_close=prev_close, name=name, qty=qty)))

        elif name == "expanding_final_hour" or sc.get("kind") == "final_hour":
            prm = FinalHourParams(
                signal_hm=int(sc.get("signal_hm", 1455)),
                exit_by=int(sc.get("exit_by", 1550)),
                min_ret_pct=float(sc.get("min_ret_pct", 0.35)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 250.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 0.0)),
                limit_offset_pts=float(sc.get("limit_offset_pts", 2.0)),
            )
            out.append((prio, FinalHourBook(prm, venue, day, prev_close=prev_close, name=name, qty=qty)))

        elif name in ("expanding_true_rejection", "medium_true_rejection_midday", "expanding_true_rejection_midday") or sc.get("kind") == "true_rejection":
            prm = TrueRejectionParams(
                first_entry=int(sc.get("first_entry", 935)),
                last_entry=int(sc.get("last_entry", 1015)),
                exit_by=int(sc.get("exit_by", 1300)),
                max_fail_bars=int(sc.get("max_fail_bars", 3)),
                min_body_frac=float(sc.get("min_body_frac", 0.40)),
                buffer_pts=float(sc.get("buffer_pts", 2.0)),
                limit_offset_pts=float(sc.get("limit_offset_pts", 2.0)),
                stop_atr=float(sc.get("stop_atr", 2.5)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 250.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 275.0)),
                max_trades=int(sc.get("max_trades", 4)),
                max_losses=int(sc.get("max_losses", 2)),
                skip_with_gap_pct=float(sc.get("skip_with_gap_pct", 0.0)),
                gap_mode=str(sc.get("gap_mode", "none")),
                or_gate=bool(sc.get("or_gate", True)),
            )
            out.append((prio, TrueRejectionBook(
                prm, venue, day,
                levels=(v2_levels if v2_levels is not None else levels),
                prev_close=prev_close,
                regime=str(sc.get("regime", regime)),
                name=name, qty=qty,
            )))

        elif name == "low_ema15m_midday" or sc.get("kind") == "ema15m_pullback":
            prm = EMA15mPullbackParams(
                ema_period=int(sc.get("ema_period", 20)),
                first_entry=int(sc.get("first_entry", 1130)),
                last_entry=int(sc.get("last_entry", 1430)),
                exit_by=int(sc.get("exit_by", 1500)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 300.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 450.0)),
                max_trades=int(sc.get("max_trades", 2)),
            )
            out.append((prio, EMA15mPullbackBook(prm, venue, day, ema_state=ema15_state, name=name, qty=qty)))

        elif name == "low_late_fade" or sc.get("kind") == "late_day_fade":
            prm = LateDayFadeParams(
                signal_hm=int(sc.get("signal_hm", 1355)),
                exit_by=int(sc.get("exit_by", 1555)),
                min_ret_pct=float(sc.get("min_ret_pct", 0.25)),
                stop_loss_usd=float(sc.get("stop_loss_usd", 175.0)),
                take_profit_usd=float(sc.get("take_profit_usd", 125.0)),
                limit_offset_pts=float(sc.get("limit_offset_pts", 2.0)),
            )
            out.append((prio, LateDayFadeBook(prm, venue, day, prev_close=prev_close, name=name, qty=qty)))

    out.sort(key=lambda pair: pair[0])
    return [b for _, b in out]


def _clamp(val: float, lo: float, hi: float, venue: Venue) -> float:
    return venue.round(min(max(val, lo), hi))


def _try_fill_entry(
    e: Entry,
    o: float,
    h: float,
    l: float,
    venue: Venue,
    enforce_limit_cap: bool = True,
) -> float | None:
    """Bar-printable entry fill matching live IBKR LMT / STP_LMT behavior."""
    otype = e.meta.get("order_type", "STP_LMT")
    t = venue.tick

    if otype == "RESTING_LMT":
        # Passive resting limit: bar must print through `e.limit`
        if e.side > 0:
            if l > e.limit:
                return None
            raw = min(o, e.limit) + t
        else:
            if h < e.limit:
                return None
            raw = max(o, e.limit) - t
        return _clamp(raw, l, h, venue)

    if otype == "LMT":
        # Marketable limit sent at prior bar close -> executes at bar open + 1 tick adverse slip
        raw = o + e.side * t
        if enforce_limit_cap:
            if e.side > 0 and raw > e.limit:
                if l > e.limit:
                    return None
                raw = min(raw, e.limit)
            elif e.side < 0 and raw < e.limit:
                if h < e.limit:
                    return None
                raw = max(raw, e.limit)
        return _clamp(raw, l, h, venue)

    # STP_LMT: stop trigger must be touched on bar [l, h]
    if e.side > 0:
        if h < e.trigger:
            return None
        raw = max(o, e.trigger) + t
        if enforce_limit_cap and raw > e.limit:
            if l > e.limit:
                return None
            raw = e.limit
        return _clamp(raw, l, h, venue)
    else:
        if l > e.trigger:
            return None
        raw = min(o, e.trigger) - t
        if enforce_limit_cap and raw < e.limit:
            if h < e.limit:
                return None
            raw = e.limit
        return _clamp(raw, l, h, venue)


def _check_intrabar_exit(
    book: SpecialistBook,
    k: int,
    o: float,
    h: float,
    l: float,
    same_bar_fill: bool,
    allow_same_bar_tp: bool = True,
) -> bool:
    """Worst-case intrabar exit: Stop Loss is ALWAYS evaluated BEFORE Take Profit."""
    p = book.pos
    if p is None:
        return False
    v = book.venue
    t = v.tick

    # 1. Stop Loss FIRST
    sl = book.stop_price()
    if sl is not None:
        if p.side > 0 and l <= sl:
            ref = p.entry if same_bar_fill else min(o, sl)
            ex = _clamp(min(ref, sl) - t, l, h, v)
            book.on_exit(k, ex, "stop")
            return True
        if p.side < 0 and h >= sl:
            ref = p.entry if same_bar_fill else max(o, sl)
            ex = _clamp(max(ref, sl) + t, l, h, v)
            book.on_exit(k, ex, "stop")
            return True

    # 2. Take Profit SECOND (disallowed on entry bar for passive resting limit fills)
    tp = book.tp_price()
    if tp is not None and (not same_bar_fill or allow_same_bar_tp):
        if p.side > 0 and h >= tp:
            ref = p.entry if same_bar_fill else o
            ex = _clamp(max(ref, tp), l, h, v)
            book.on_exit(k, ex, "tp")
            return True
        if p.side < 0 and l <= tp:
            ref = p.entry if same_bar_fill else o
            ex = _clamp(min(ref, tp), l, h, v)
            book.on_exit(k, ex, "tp")
            return True

    return False


def replay_book(
    book: SpecialistBook,
    exe_bars: list[tuple[int, float, float, float, float, float]],
    sig_bars: list[tuple[int, float, float, float, float, float]] | None = None,
    enforce_limit_cap: bool = True,
) -> list[dict]:
    """Replay one session of 5-minute RTH bars through a single SpecialistBook."""
    sb = sig_bars if sig_bars is not None else exe_bars
    n = min(len(exe_bars), len(sb))
    v = book.venue
    t = v.tick

    for k in range(n):
        shm, so, sh, sl_, sc, sv = sb[k]
        ehm, eo, eh, el, ec, ev = exe_bars[k]
        book.sig.append(shm, so, sh, sl_, sc, sv)
        book.exe.append(ehm, eo, eh, el, ec, ev)

        same_bar_fill = False
        allow_same_bar_tp = True
        if book.pos is None and book.entries:
            for e in list(book.entries):
                if not (e.first_bar <= k <= e.last_bar):
                    continue
                fpx = _try_fill_entry(e, eo, eh, el, v, enforce_limit_cap=enforce_limit_cap)
                if fpx is not None:
                    book.on_entry_fill(k, e, fpx, e.qty)
                    same_bar_fill = True
                    allow_same_bar_tp = (e.meta.get("order_type") != "RESTING_LMT")
                    break

        if book.pos is not None:
            _check_intrabar_exit(book, k, eo, eh, el, same_bar_fill=same_bar_fill, allow_same_bar_tp=allow_same_bar_tp)

        action = book.on_bar_close(k)
        if action == "flatten" and book.pos is not None:
            ex = _clamp(ec - book.pos.side * t, el, eh, v)
            book.on_exit(k, ex, "eod")
            book.entries = []

    if book.pos is not None and n > 0:
        _, _, eh, el, ec, _ = exe_bars[n - 1]
        ex = _clamp(ec - book.pos.side * t, el, eh, v)
        book.on_exit(n - 1, ex, "eod")
    return list(book.trades)


def replay_session(
    books: list[SpecialistBook],
    exe_bars: list[tuple[int, float, float, float, float, float]],
    sig_bars: list[tuple[int, float, float, float, float, float]] | None = None,
    max_open_contracts: int = 1,
    enforce_limit_cap: bool = True,
) -> list[dict]:
    """Replay one session across multiple books simultaneously with a strict shared contract cap."""
    sb = sig_bars if sig_bars is not None else exe_bars
    n = min(len(exe_bars), len(sb))

    for k in range(n):
        shm, so, sh, sl_, sc, sv = sb[k]
        ehm, eo, eh, el, ec, ev = exe_bars[k]
        for b in books:
            b.sig.append(shm, so, sh, sl_, sc, sv)
            b.exe.append(ehm, eo, eh, el, ec, ev)

        open_qty = sum(b.pos.qty for b in books if b.pos is not None)
        filled_this_bar: dict[str, bool] = {}  # book_name -> allow_same_bar_tp

        for b in books:
            if b.pos is None and b.entries and open_qty < max_open_contracts:
                for e in list(b.entries):
                    if not (e.first_bar <= k <= e.last_bar):
                        continue
                    if open_qty + e.qty > max_open_contracts:
                        continue
                    fpx = _try_fill_entry(e, eo, eh, el, b.venue, enforce_limit_cap=enforce_limit_cap)
                    if fpx is not None:
                        b.on_entry_fill(k, e, fpx, e.qty)
                        open_qty += e.qty
                        filled_this_bar[b.name] = (e.meta.get("order_type") != "RESTING_LMT")
                        break

        for b in books:
            if b.pos is not None:
                _check_intrabar_exit(
                    b, k, eo, eh, el,
                    same_bar_fill=(b.name in filled_this_bar),
                    allow_same_bar_tp=filled_this_bar.get(b.name, True),
                )

        open_qty = sum(b.pos.qty for b in books if b.pos is not None)
        for b in books:
            b.allow_entries = (open_qty < max_open_contracts)
            action = b.on_bar_close(k)
            if action == "flatten" and b.pos is not None:
                ex = _clamp(ec - b.pos.side * b.venue.tick, el, eh, b.venue)
                b.on_exit(k, ex, "eod")
                b.entries = []
                open_qty = sum(bk.pos.qty for bk in books if bk.pos is not None)

    if n > 0:
        _, _, eh, el, ec, _ = exe_bars[n - 1]
        for b in books:
            if b.pos is not None:
                ex = _clamp(ec - b.pos.side * b.venue.tick, el, eh, b.venue)
                b.on_exit(n - 1, ex, "eod")

    all_trades: list[dict] = []
    for b in books:
        all_trades.extend(b.trades)
    all_trades.sort(key=lambda tr: (tr["day"], tr["t_in"], tr["t_out"]))
    return all_trades
