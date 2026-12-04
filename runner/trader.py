"""Live / Paper / Dry-Run Session Runner for Micro Nasdaq 4-Regime Specialists.

Usage:
  python -m runner.trader --dry-run
  python -m runner.trader --paper
  python -m runner.trader --live          # requires allow_live: true & pinned account locally

Design:
  - Dedicated IBKR client_id (default 105) and orderRef namespace `MNS|...` so it runs safely
    alongside `ibkr-pivot-live` (client_id 101, `MPV|...`) without any collision.
  - Pre-open 4-regime volatility classification using strictly prior-day QQQ + ^VIX closes.
  - Warmup pulls 6 days of 5-minute QQQ RTH bars strictly < today to seed `ContinuousSuperTrend`
    causally and compute prior-session floor pivots & previous close.
  - Only the enabled specialist book(s) assigned to today's volatility regime are activated.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from backtest.sim import build_books_for_regime
from regime.vol_regime import RegimeSnapshot, fetch_today_regime
from runner.notify import Notifier
from runner.orders import OrderManager, parse_ref
from strategies.books import SpecialistBook, Venue
from strategies.indicators import ContinuousEMA15m, ContinuousSuperTrend, floor_pivots, floor_pivots_v2

NY = ZoneInfo("America/New_York")
log = logging.getLogger("trader")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _bar_ny_date_hm(bar_date: Any) -> tuple[str, int]:
    if isinstance(bar_date, datetime):
        dt = bar_date.astimezone(NY) if bar_date.tzinfo else bar_date.replace(tzinfo=NY)
        return dt.strftime("%Y-%m-%d"), dt.hour * 100 + dt.minute
    s = str(bar_date)
    # Handles "YYYYMMDD  HH:MM:SS" or ISO strings
    parts = s.replace("T", " ").split()
    d_raw = parts[0].replace("-", "")
    day = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
    hm = 0
    if len(parts) > 1 and ":" in parts[1]:
        hh, mm = parts[1].split(":")[:2]
        hm = int(hh) * 100 + int(mm)
    return day, hm


def filter_rth_bars(
    raw_bars: list[Any],
    today_str: str,
) -> tuple[list[tuple[int, float, float, float, float, float]], list[tuple[int, float, float, float, float, float]], tuple[float, float, float] | None]:
    """Split raw IBKR 5-minute bars into:
      - prior_rth: completed RTH bars (09:30..15:55) strictly < today_str (for ContinuousSuperTrend)
      - today_rth: completed RTH bars on today_str
      - prev_hlc: (High, Low, Close) of the most recent completed trading session < today_str
    """
    prior_by_day: dict[str, list[tuple[int, float, float, float, float, float]]] = {}
    today_rth: list[tuple[int, float, float, float, float, float]] = []

    for b in raw_bars:
        day, hm = _bar_ny_date_hm(b.date)
        if not (930 <= hm <= 1555):
            continue
        tup = (hm, float(b.open), float(b.high), float(b.low), float(b.close), float(getattr(b, "volume", 0.0) or 0.0))
        if day < today_str:
            prior_by_day.setdefault(day, []).append(tup)
        elif day == today_str:
            today_rth.append(tup)

    prior_days = sorted(prior_by_day)
    prior_rth: list[tuple[int, float, float, float, float, float]] = []
    for d in prior_days:
        prior_rth.extend(prior_by_day[d])

    prev_hlc = None
    if prior_days:
        last_bars = prior_by_day[prior_days[-1]]
        prev_hlc = (
            max(x[2] for x in last_bars),
            min(x[3] for x in last_bars),
            last_bars[-1][4],
        )
    return prior_rth, today_rth, prev_hlc


class SpecialistSession:
    """Core event-driven session coordinator shared by live IBKR runner and FakeGateway selftest."""

    def __init__(
        self,
        cfg: dict[str, Any],
        day: str,
        regime: RegimeSnapshot,
        om: OrderManager,
        books: list[SpecialistBook],
        notifier: Notifier | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.day = day
        self.regime = regime
        self.om = om
        self.books = books
        self.book_map: dict[str, SpecialistBook] = {b.name: b for b in books}
        self.notifier = notifier
        self.max_open = int(cfg.get("risk", {}).get("max_open_contracts", 1))
        self.daily_loss_limit = float(cfg.get("risk", {}).get("daily_loss_limit_usd", 900.0))
        self.halted = False
        self.bar_idx = -1
        self.last_exe_close = 0.0
        self.state_dir = state_dir
        self._journal_path: Path | None = None
        if state_dir is not None:
            state_dir.mkdir(parents=True, exist_ok=True)
            self._journal_path = state_dir / f"events_{day}.jsonl"

    def _journal(self, event: str, **payload: Any) -> None:
        if self._journal_path is None:
            return
        rec = {"ts": datetime.now(NY).isoformat(timespec="seconds"), "day": self.day, "event": event, **payload}
        with self._journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def open_contracts(self) -> int:
        return sum(b.pos.qty for b in self.books if b.pos is not None)

    def realized_pnl(self) -> float:
        return sum(tr["pnl"] for b in self.books for tr in b.trades)

    def _check_daily_loss(self) -> None:
        pnl = self.realized_pnl()
        if not self.halted and pnl <= -abs(self.daily_loss_limit):
            self.halted = True
            self.om.cancel_all_entries()
            msg = f"DAILY LOSS LIMIT HIT ({pnl:+.2f} <= -{self.daily_loss_limit:.2f}) — halting new entries"
            log.error(msg)
            self._journal("halt", reason="daily_loss_limit", pnl=round(pnl, 2))
            if self.notifier:
                self.notifier.send(f"[MNQ Specialists] {msg}")

    def on_fill(self, order_ref: str, fill_px: float, qty: int, bar_k: int | None = None) -> None:
        """Process an IBKR (or FakeGateway) execution fill identified by `MNS|book|role|uid`."""
        parsed = parse_ref(order_ref)
        if parsed is None:
            return
        book_name, role, uid = parsed
        book = self.book_map.get(book_name)
        if book is None:
            return
        # Live fills occur during the in-progress bar after `self.bar_idx`; FakeGateway passes explicit `bar_k`
        k = (self.bar_idx + 1) if bar_k is None else bar_k

        if role in ("ent", "rent"):
            br = self.om.promote_filled_bracket(uid)
            if br is None or br.entry is None:
                return
            book.on_entry_fill(k, br.entry, fill_px, qty)
            # Re-center protective stop and TP around the ACTUAL fill price
            if book.pos is not None:
                self.om.update_stop(book_name, book.pos.sl)
                if book.pos.tp is not None:
                    self.om.update_tp(book_name, book.pos.tp, force=True)
            # Enforce strict 1-contract cap: cancel any competing pending entries immediately
            if self.open_contracts() >= self.max_open:
                self.om.cancel_all_entries()
            self._journal("entry_fill", book=book_name, side=br.side, px=fill_px, qty=qty, sl=book.stop_price(), tp=book.tp_price())
            log.info("ENTRY FILL %s side=%+d px=%.2f qty=%d sl=%s tp=%s", book_name, br.side, fill_px, qty, book.stop_price(), book.tp_price())
            if self.notifier:
                side_txt = "BUY" if br.side > 0 else "SELL"
                self.notifier.send(
                    f"[MNQ Specialists] FILL {book_name} {side_txt} {qty} @ {fill_px:.2f} "
                    f"stop {book.stop_price()} target {book.tp_price()}"
                )

        elif role in ("sl", "tp", "flat"):
            if book.pos is None:
                return
            reason = "stop" if role == "sl" else ("tp" if role == "tp" else (uid or "eod"))
            tr = book.on_exit(k, fill_px, reason)
            self.om.clear_position_children(book_name)
            self._journal("exit_fill", **tr)
            log.info("EXIT FILL %s reason=%s px=%.2f pnl=%+.2f", book_name, reason, fill_px, tr["pnl"])
            if self.notifier:
                side_txt = "LONG" if tr.get("side", 0) > 0 else "SHORT"
                self.notifier.send(
                    f"[MNQ Specialists] CLOSED {book_name} {side_txt} {tr.get('qty')} {reason}: "
                    f"{tr.get('entry')} -> {fill_px:.2f} pnl {tr.get('pnl', 0):+.2f} | day {self.realized_pnl():+.2f}"
                )
            self._check_daily_loss()

    def check_tp_backstop(self, live_px: float) -> None:
        """1-second backstop: if a book has a target price but no live TP child on IBKR, flatten on touch."""
        if live_px <= 0:
            return
        for b in self.books:
            if b.pos is None or b.pos.tp is None:
                continue
            if b.name in self.om.tps:
                continue
            if (b.pos.side > 0 and live_px >= b.pos.tp) or (b.pos.side < 0 and live_px <= b.pos.tp):
                log.warning("TP backstop triggered for %s at %.2f (tp=%.2f)", b.name, live_px, b.pos.tp)
                self.om.flatten_book(b.name, b.pos.side, b.pos.qty, live_px, reason="tp_backstop")

    def on_bar_close(
        self,
        sig_bar: tuple[int, float, float, float, float, float],
        exe_bar: tuple[int, float, float, float, float, float],
    ) -> None:
        """Advance all active books by one completed 5-minute RTH bar and sync working brackets."""
        self.bar_idx += 1
        k = self.bar_idx
        self.last_exe_close = float(exe_bar[4])

        # Expire any unfilled 1-bar entries whose last_bar <= k
        for uid, br in list(self.om.brackets.items()):
            if br.last_bar <= k:
                self.om.cancel_bracket(uid)

        for b in self.books:
            b.sig.append(*sig_bar)
            b.exe.append(*exe_bar)

        open_qty = self.open_contracts()
        for b in self.books:
            b.allow_entries = (not self.halted) and (open_qty < self.max_open)
            action = b.on_bar_close(k)
            if action == "flatten" and b.pos is not None:
                self.om.flatten_book(b.name, b.pos.side, b.pos.qty, exe_bar[4], reason="eod")
                b.entries = []
            elif b.pos is not None:
                # Sync stop/TP if modified
                self.om.update_stop(b.name, b.pos.sl)
                if b.pos.tp is not None:
                    self.om.update_tp(b.name, b.pos.tp)

        # Place new brackets (strictly respecting max_open_contracts)
        if not self.halted and self.open_contracts() < self.max_open:
            pending_qty = sum(br.entry.qty for br in self.om.brackets.values() if br.entry is not None)
            for b in self.books:
                if b.pos is not None or not b.entries:
                    continue
                for e in b.entries:
                    if self.open_contracts() + pending_qty + e.qty > self.max_open:
                        break
                    br = self.om.place_bracket(b.name, e)
                    if br is not None:
                        pending_qty += e.qty
                        self._journal("entry_armed", book=b.name, uid=e.uid, side=e.side, trig=e.trigger, lmt=e.limit, sl=e.stop0, tp=e.meta.get("tp_px"))

    def flatten_all(self, reason: str = "shutdown") -> None:
        self.om.cancel_all_entries()
        for b in self.books:
            if b.pos is not None:
                self.om.flatten_book(b.name, b.pos.side, b.pos.qty, self.last_exe_close or b.pos.entry, reason=reason)


async def _connect_with_retry(ib: Any, host: str, port: int, client_id: int, notifier: Notifier) -> bool:
    """Gateway may be down at the open or may drop later. Retry every minute until 16:00 ET."""
    tries = 0
    last_alert = 0.0
    while True:
        try:
            if not ib.isConnected():
                await ib.connectAsync(host, port, clientId=client_id, timeout=20)
            if tries:
                notifier.send(f"[MNQ Specialists] OK: connected to IB Gateway port {port} after {tries} failed tries")
            return True
        except Exception as ex:  # noqa: BLE001
            tries += 1
            try:
                ib.disconnect()
            except Exception:  # noqa: BLE001
                pass
            now = datetime.now(NY)
            if now.weekday() >= 5 or now.hour >= 16:
                log.error("giving up on IB Gateway at the close after %d tries", tries)
                notifier.send("[MNQ Specialists] CRITICAL: never connected to IB Gateway today; stopping at the close")
                return False
            log.error("cannot connect to IB Gateway on port %d (try %d): %s", port, tries, ex)
            if tries == 1 or time.monotonic() - last_alert >= 600:
                notifier.send(
                    f"[MNQ Specialists] CRITICAL: cannot connect to IB Gateway on port {port} "
                    f"({type(ex).__name__}). Retrying every minute."
                )
                last_alert = time.monotonic()
            await asyncio.sleep(60)


async def _resolve_front_mnq(ib: Any, sym_cfg: dict[str, Any]):
    try:
        from ib_async import Future
    except ImportError:
        from ib_insync import Future

    fut = Future(symbol=sym_cfg["execution"], exchange=sym_cfg["exchange"], currency=sym_cfg["currency"])
    details = await ib.reqContractDetailsAsync(fut)
    today_ymd = datetime.now(NY).strftime("%Y%m%d")
    valid = [d.contract for d in details if d.contract.lastTradeDateOrContractMonth >= today_ymd]
    valid.sort(key=lambda c: c.lastTradeDateOrContractMonth)
    if not valid:
        raise RuntimeError(f"No active future contract found for {sym_cfg['execution']}")
    contract = valid[0]
    await ib.qualifyContractsAsync(contract)
    return contract


async def run_live_session(cfg_path: Path, mode: str) -> None:
    try:
        from ib_async import IB, Stock
    except ImportError:
        from ib_insync import IB, Stock

    cfg = load_config(cfg_path)
    ib_cfg = cfg["ib"]
    sym_cfg = cfg["symbol"]
    reg_cfg = cfg["regime"]

    dry_run = (mode == "dry-run")
    is_live = (mode == "live")
    if is_live:
        if not ib_cfg.get("allow_live", False):
            log.critical("REFUSING --live: ib.allow_live is false in config.")
            raise SystemExit(2)
        if not ib_cfg.get("account"):
            log.critical("REFUSING --live: ib.account must be pinned locally.")
            raise SystemExit(2)

    port = int(ib_cfg["port"] if is_live else ib_cfg.get("paper_port", 4002))
    client_id = int(ib_cfg.get("client_id", 105))
    today_str = datetime.now(NY).strftime("%Y-%m-%d")

    snap = fetch_today_regime(
        today_str=today_str,
        low_max=float(reg_cfg.get("low_max_pct", 1.15)),
        high_min=float(reg_cfg.get("high_min_pct", 1.52)),
    )
    if snap is None:
        raise SystemExit("Failed to classify pre-open volatility regime (QQQ/^VIX unavailable).")

    log.info(
        "PRE-OPEN REGIME (%s as_of %s): %s | forecast=%.2f%% r5=%.2f%% r22=%.2f%% vix=%.2f",
        snap.for_day, snap.as_of, snap.label, snap.forecast_pct, snap.r5_pct, snap.r22_pct, snap.vix,
    )

    notifier = Notifier(enabled=not dry_run)
    ib = IB()
    if not await _connect_with_retry(ib, ib_cfg["host"], port, client_id, notifier):
        return
    log.info("Connected to IBKR %s:%d clientId=%d mode=%s", ib_cfg["host"], port, client_id, mode)

    try:
        mnq = await _resolve_front_mnq(ib, sym_cfg)
        qqq = Stock(sym_cfg["signal"], "SMART", sym_cfg["currency"])
        await ib.qualifyContractsAsync(qqq)
        log.info("Qualified contracts: signal=%s execution=%s", qqq.localSymbol or qqq.symbol, mnq.localSymbol)

        warmup = str(reg_cfg.get("warmup_days", "6 D"))
        qqq_hist = await ib.reqHistoricalDataAsync(
            qqq, endDateTime="", durationStr=warmup, barSizeSetting="5 mins",
            whatToShow="TRADES", useRTH=False, formatDate=1, keepUpToDate=False,
        )
        mnq_hist = await ib.reqHistoricalDataAsync(
            mnq, endDateTime="", durationStr=warmup, barSizeSetting="5 mins",
            whatToShow="TRADES", useRTH=False, formatDate=1, keepUpToDate=False,
        )
        qqq_prior, qqq_today, prev_hlc = filter_rth_bars(qqq_hist, today_str)
        _, mnq_today, _ = filter_rth_bars(mnq_hist, today_str)
        if prev_hlc is None:
            raise RuntimeError("Could not determine prior completed RTH High/Low/Close from QQQ warmup bars.")

        levels = floor_pivots(*prev_hlc, extended=False)
        v2_levels = floor_pivots_v2(*prev_hlc, extended=False)
        prev_close = prev_hlc[2]

        # Seed ContinuousSuperTrend & ContinuousEMA15m strictly on completed prior-session bars (< today)
        st_cfg = cfg.get("specialists", {}).get("medium_st_vwap", {})
        st_state = ContinuousSuperTrend(
            period=int(st_cfg.get("st_period", 10)),
            multiplier=float(st_cfg.get("st_multiplier", 2.0)),
        )
        st_state.seed_history(qqq_prior)
        ema_cfg = cfg.get("specialists", {}).get("low_ema15m_midday", {})
        ema15_state = ContinuousEMA15m(period=int(ema_cfg.get("ema_period", 20)))
        ema15_state.seed_history(qqq_prior)
        log.info(
            "Warmup complete: seeded ContinuousSuperTrend (dir=%+d) & ContinuousEMA15m (ema=%.2f) on %d prior 5m bars | prev_close=%.2f",
            st_state.direction, ema15_state.ema_val or 0.0, len(qqq_prior), prev_close,
        )

        books = build_books_for_regime(
            cfg, today_str, snap.regime, levels, prev_close,
            st_state=st_state, v2_levels=v2_levels, ema15_state=ema15_state,
        )
        log.info("Active specialists for %s: %s", snap.label, [b.name for b in books] or ["NONE"])
        if notifier:
            notifier.send(
                f"[MNQ Specialists] {today_str} ({mode.upper()})\n"
                f"Regime: {snap.label} (forecast {snap.forecast_pct:.2f}%)\n"
                f"Active: {', '.join(b.name for b in books) or 'None'}"
            )

        venue = Venue(
            tick=float(sym_cfg.get("tick", 0.25)),
            pv=float(sym_cfg.get("point_value", 2.0)),
            fee_fixed=float(sym_cfg.get("commission_round_trip", 1.24)),
        )
        om = OrderManager(
            ib=ib,
            contract=mnq,
            venue=venue,
            account=str(ib_cfg.get("account", "") or ""),
            dry_run=dry_run,
            max_daily_orders=int(cfg.get("risk", {}).get("max_daily_orders", 30)),
        )
        state_dir = Path(__file__).resolve().parents[1] / "state"
        sess = SpecialistSession(cfg, today_str, snap, om, books, notifier=notifier, state_dir=state_dir)

        # Catch up any already-closed RTH bars today (without placing retroactive entries)
        n_catchup = min(len(qqq_today), len(mnq_today))
        if n_catchup > 0:
            log.info("Catching up %d already-completed bars today (signals suppressed during catchup)", n_catchup)
            old_halt = sess.halted
            sess.halted = True
            for i in range(n_catchup):
                sess.on_bar_close(qqq_today[i], mnq_today[i])
            sess.halted = old_halt

        # Hook execution fills
        def _on_exec(trade, fill):
            ref = getattr(trade.order, "orderRef", "") or ""
            px = float(fill.execution.price)
            qty = int(fill.execution.shares)
            sess.on_fill(ref, px, qty)

        ib.execDetailsEvent += _on_exec

        # Subscribe to live 5-minute streaming bars + 1-second TP backstop ticker
        qqq_stream = None
        mnq_stream = None
        mnq_ticker = ib.reqMktData(mnq, "", False, False)
        seen_hm: set[int] = {b[0] for b in qqq_today[:n_catchup]}
        latest_sig: dict[int, tuple[int, float, float, float, float, float]] = {}
        latest_exe: dict[int, tuple[int, float, float, float, float, float]] = {}

        def _try_dispatch_bar(hm: int) -> None:
            if hm in seen_hm:
                return
            if hm in latest_sig and hm in latest_exe:
                seen_hm.add(hm)
                sess.on_bar_close(latest_sig[hm], latest_exe[hm])

        def _on_bars(bars, has_new_bar, is_sig: bool):
            if not has_new_bar or len(bars) < 2:
                return
            closed = bars[-2]
            day, hm = _bar_ny_date_hm(closed.date)
            if day != today_str or not (930 <= hm <= 1555):
                return
            tup = (hm, float(closed.open), float(closed.high), float(closed.low), float(closed.close), float(getattr(closed, "volume", 0.0) or 0.0))
            if is_sig:
                latest_sig[hm] = tup
            else:
                latest_exe[hm] = tup
            _try_dispatch_bar(hm)

        async def _subscribe_streams():
            nonlocal qqq_stream, mnq_stream
            qqq_stream = await ib.reqHistoricalDataAsync(
                qqq, endDateTime="", durationStr="1 D", barSizeSetting="5 mins",
                whatToShow="TRADES", useRTH=False, formatDate=1, keepUpToDate=True,
            )
            mnq_stream = await ib.reqHistoricalDataAsync(
                mnq, endDateTime="", durationStr="1 D", barSizeSetting="5 mins",
                whatToShow="TRADES", useRTH=False, formatDate=1, keepUpToDate=True,
            )
            qqq_stream.updateEvent += lambda b, h: _on_bars(b, h, True)
            mnq_stream.updateEvent += lambda b, h: _on_bars(b, h, False)

        await _subscribe_streams()

        told_drop = False
        told_external = False
        account = str(ib_cfg.get("account") or "")

        def _mnq_qty() -> int:
            qty = 0
            for pos in ib.positions():
                if account and pos.account != account:
                    continue
                if getattr(pos.contract, "symbol", "") == sym_cfg["execution"]:
                    qty += int(pos.position)
            return qty

        def _on_error(reqId, errorCode, errorString, contract):
            nonlocal told_drop
            if errorCode == 1100:
                log.error("IBKR connectivity lost (1100): %s", errorString)
                if not told_drop:
                    notifier.send("[MNQ Specialists] CRITICAL: IB Gateway connection dropped. Retrying until it is back.")
                    told_drop = True
            elif errorCode in (1101, 1102):
                log.warning("IBKR connectivity restored (code %d) — resubscribing bar feeds", errorCode)
                notifier.send(f"[MNQ Specialists] OK: IB Gateway connection restored ({errorCode}).")
                told_drop = False
                asyncio.ensure_future(_subscribe_streams())

        ib.errorEvent += _on_error

        log.info("Entering live event loop until 15:58 ET...")
        while True:
            now = datetime.now(NY)
            hm_now = now.hour * 100 + now.minute
            if hm_now >= 1558:
                log.info("End of RTH session reached (15:58 ET) — flattening any open position")
                sess.flatten_all(reason="session_end")
                all_tr = [tr for b in sess.books for tr in b.trades]
                wins = sum(1 for tr in all_tr if tr.get("pnl", 0) > 0)
                losses = sum(1 for tr in all_tr if tr.get("pnl", 0) < 0)
                day_pnl = sess.realized_pnl()
                log.info("EOD SUMMARY (%s): trades=%d (%dW/%dL) net=%+.2f", today_str, len(all_tr), wins, losses, day_pnl)
                if notifier:
                    notifier.send(
                        f"[MNQ Specialists] EOD {today_str} ({snap.label})\n"
                        f"Trades: {len(all_tr)} ({wins}W / {losses}L) | Day Net: ${day_pnl:+.2f}"
                    )
                break
            if not ib.isConnected():
                log.error("IB Gateway socket is down; retrying")
                told_drop = True
                if not await _connect_with_retry(ib, ib_cfg["host"], port, client_id, notifier):
                    break
                told_drop = False
                try:
                    ib.errorEvent -= _on_error
                except Exception:  # noqa: BLE001
                    pass
                ib.errorEvent += _on_error
                await _subscribe_streams()
                try:
                    mnq_ticker = ib.reqMktData(mnq, "", False, False)
                except Exception as ex:  # noqa: BLE001
                    log.warning("market data resubscribe failed: %s", ex)
                continue
            if sess.open_contracts() == 0:
                held = _mnq_qty()
                if held != 0 and not told_external:
                    notifier.send(
                        f"[MNQ Specialists] CRITICAL: account already holds {held} {sym_cfg['execution']}. "
                        "No new entry until that position is flat."
                    )
                    sess.halted = True
                    told_external = True
                elif held == 0 and told_external and sess.realized_pnl() > -abs(sess.daily_loss_limit):
                    sess.halted = False
                    told_external = False
            last_px = float(getattr(mnq_ticker, "last", 0.0) or getattr(mnq_ticker, "close", 0.0) or 0.0)
            if last_px > 0:
                sess.check_tp_backstop(last_px)
            await asyncio.sleep(1.0)
    finally:
        ib.disconnect()
        log.info("Disconnected cleanly.")


def main(argv: list[str] | None = None) -> None:
    log_dir = Path(__file__).resolve().parents[1] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"live_{datetime.now(NY).strftime('%Y-%m-%d')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    ap = argparse.ArgumentParser(description="Micro Nasdaq 4-Regime Specialists Runner")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="Log signals/orders without sending to IBKR")
    g.add_argument("--paper", action="store_true", help="Trade against IBKR Paper Gateway (port 4002)")
    g.add_argument("--live", action="store_true", help="Trade LIVE (requires allow_live: true & pinned account)")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "specialists.yaml")
    args = ap.parse_args(argv)
    mode = "live" if args.live else ("paper" if args.paper else "dry-run")
    asyncio.run(run_live_session(args.config, mode))


if __name__ == "__main__":
    main()
