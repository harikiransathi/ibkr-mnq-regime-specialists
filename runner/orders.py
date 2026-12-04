"""IBKR OrderManager for Micro Nasdaq 4-Regime Specialists.

Hard-won IBKR live-execution safety guardrails baked in:
  1. Unique `orderRef` namespace `MNS|<book>|<role>|<uid>` so this runner NEVER collides with
     `ibkr-pivot-live` (`MPV|...`) or any other strategy sharing the same IBKR account.
  2. NEVER set a manual `ocaGroup` on 3-leg bracket children (`parentId != 0`): IBKR auto-links
     bracket siblings internally, and adding manual `ocaGroup` causes Error 10326 on stop edits.
  3. Always set `order.transmit = True` before modifying a live working stop child so the edit
     actually transmits instead of sitting as Held/PreSubmitted.
  4. Never send standalone unlinked Take Profit limit orders without an active bracket parent
     (prevents Error 201 / accidental naked position flips).
  5. Apply a 2.5-point deadband on Take Profit updates to avoid unnecessary order revisions.
  6. Never send raw MKT orders for entries — always bounded LMT or STP LMT.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from strategies.books import Entry, Venue

log = logging.getLogger("orders")
REF_PREFIX = "MNS"
TP_DEADBAND_PTS = 2.5


def make_ref(book: str, role: str, uid: str) -> str:
    return f"{REF_PREFIX}|{book}|{role}|{uid}"


def parse_ref(ref: str) -> tuple[str, str, str] | None:
    parts = (ref or "").split("|", 3)
    if len(parts) != 4 or parts[0] != REF_PREFIX:
        return None
    return parts[1], parts[2], parts[3]


@dataclass
class Bracket:
    book: str
    uid: str
    side: int
    parent_trade: object
    stop_trade: object
    tp_trade: object | None = None
    last_bar: int = 0
    entry: Entry | None = None


class OrderManager:
    """Manages 3-leg IBKR brackets, protective stops, and clean EOD flatten."""

    def __init__(
        self,
        ib: object,
        contract: object,
        venue: Venue,
        account: str = "",
        dry_run: bool = False,
        max_daily_orders: int = 30,
    ) -> None:
        self.ib = ib
        self.contract = contract
        self.venue = venue
        self.account = account
        self.dry_run = dry_run
        self.max_daily_orders = int(max_daily_orders)
        self.orders_sent = 0
        self.brackets: dict[str, Bracket] = {}   # uid -> Bracket (working entries)
        self.stops: dict[str, object] = {}        # book -> working stop trade
        self.tps: dict[str, object] = {}          # book -> working TP trade

    def _new_order(self, action: str, qty: int, order_type: str, **kwargs):
        try:
            from ib_async import Order
        except ImportError:
            from ib_insync import Order

        o = Order(
            action=action,
            totalQuantity=qty,
            orderType=order_type,
            tif="DAY",
            outsideRth=False,
            **kwargs,
        )
        if self.account:
            o.account = self.account
        return o

    def _check_budget(self, needed: int) -> bool:
        if self.orders_sent + needed > self.max_daily_orders:
            log.error("order budget exceeded (%d + %d > %d)", self.orders_sent, needed, self.max_daily_orders)
            return False
        return True

    def place_bracket(self, book: str, e: Entry) -> Bracket | None:
        """Place 2-leg or 3-leg bracket (Parent LMT/STP_LMT + Stop Child + optional TP Child).

        IMPORTANT: Children NEVER carry manual `ocaGroup`; IBKR auto-links siblings via `parentId`.
        """
        tp_px = e.meta.get("tp_px")
        legs = 3 if tp_px is not None else 2
        if not self._check_budget(legs):
            return None

        act = "BUY" if e.side > 0 else "SELL"
        exit_act = "SELL" if e.side > 0 else "BUY"
        otype = e.meta.get("order_type", "STP_LMT")

        if self.dry_run:
            log.info(
                "[DRY-RUN] place_bracket %s %s %s qty=%d trig=%.2f lmt=%.2f sl=%.2f tp=%s",
                book, act, otype, e.qty, e.trigger, e.limit, e.stop0, tp_px,
            )
            return None

        pid = self.ib.client.getReqId()
        sid = self.ib.client.getReqId()
        tid = self.ib.client.getReqId() if tp_px is not None else None

        if otype in ("LMT", "RESTING_LMT"):
            parent = self._new_order(
                act, e.qty, "LMT",
                orderId=pid,
                lmtPrice=self.venue.round(e.limit),
                orderRef=make_ref(book, "ent" if otype == "LMT" else "rent", e.uid),
                transmit=False,
            )
        else:
            parent = self._new_order(
                act, e.qty, "STP LMT",
                orderId=pid,
                auxPrice=self.venue.round(e.trigger),
                lmtPrice=self.venue.round(e.limit),
                orderRef=make_ref(book, "ent", e.uid),
                transmit=False,
            )

        stop_child = self._new_order(
            exit_act, e.qty, "STP",
            orderId=sid,
            parentId=pid,
            auxPrice=self.venue.round(e.stop0),
            orderRef=make_ref(book, "sl", e.uid),
            transmit=(tid is None),
        )
        # Explicitly guarantee NO manual ocaGroup on bracket children
        stop_child.ocaGroup = ""

        tp_child = None
        if tid is not None:
            tp_child = self._new_order(
                exit_act, e.qty, "LMT",
                orderId=tid,
                parentId=pid,
                lmtPrice=self.venue.round(float(tp_px)),
                orderRef=make_ref(book, "tp", e.uid),
                transmit=True,
            )
            tp_child.ocaGroup = ""

        pt = self.ib.placeOrder(self.contract, parent)
        st = self.ib.placeOrder(self.contract, stop_child)
        tt = self.ib.placeOrder(self.contract, tp_child) if tp_child is not None else None
        self.orders_sent += legs

        br = Bracket(
            book=book,
            uid=e.uid,
            side=e.side,
            parent_trade=pt,
            stop_trade=st,
            tp_trade=tt,
            last_bar=e.last_bar,
            entry=e,
        )
        self.brackets[e.uid] = br
        log.info(
            "placed bracket %s uid=%s %s %s trig=%.2f lmt=%.2f sl=%.2f tp=%s",
            book, e.uid, act, otype, e.trigger, e.limit, e.stop0, tp_px,
        )
        return br

    def promote_filled_bracket(self, uid: str) -> Bracket | None:
        br = self.brackets.pop(uid, None)
        if br is None:
            return None
        self.stops[br.book] = br.stop_trade
        if br.tp_trade is not None:
            self.tps[br.book] = br.tp_trade
        return br

    def update_stop(self, book: str, new_sl: float) -> bool:
        """Modify working protective stop child (always forces `transmit = True`)."""
        st = self.stops.get(book)
        if st is None:
            return False
        px = self.venue.round(new_sl)
        cur = float(getattr(st.order, "auxPrice", 0.0) or 0.0)
        if abs(cur - px) < self.venue.tick * 0.5:
            return False
        if self.dry_run:
            log.info("[DRY-RUN] update_stop %s -> %.2f", book, px)
            return True
        st.order.auxPrice = px
        st.order.transmit = True
        st.order.ocaGroup = ""
        self.ib.placeOrder(self.contract, st.order)
        log.info("updated stop %s: %.2f -> %.2f", book, cur, px)
        return True

    def update_tp(self, book: str, new_tp: float, force: bool = False) -> bool:
        """Modify an EXISTING working bracket TP child if moved beyond deadband.

        `force=True` is used exactly once, right after the entry fill, to re-center the target on
        the actual fill price (backtest parity). The deadband still guards all later revisions.
        NEVER places a standalone unlinked TP order when `self.tps.get(book)` is missing!
        """
        tt = self.tps.get(book)
        if tt is None:
            log.debug("skip update_tp for %s: no linked bracket TP child present", book)
            return False
        px = self.venue.round(new_tp)
        cur = float(getattr(tt.order, "lmtPrice", 0.0) or 0.0)
        if abs(cur - px) < self.venue.tick * 0.5:
            return False
        if not force and abs(cur - px) < TP_DEADBAND_PTS:
            return False
        if self.dry_run:
            log.info("[DRY-RUN] update_tp %s -> %.2f", book, px)
            return True
        tt.order.lmtPrice = px
        tt.order.transmit = True
        tt.order.ocaGroup = ""
        self.ib.placeOrder(self.contract, tt.order)
        log.info("updated TP %s: %.2f -> %.2f", book, cur, px)
        return True

    def cancel_bracket(self, uid: str) -> None:
        br = self.brackets.pop(uid, None)
        if br is None or self.dry_run:
            return
        try:
            self.ib.cancelOrder(br.parent_trade.order)
        except Exception as ex:  # noqa: BLE001
            log.warning("cancel_bracket %s error: %s", uid, ex)

    def cancel_book_entries(self, book: str) -> None:
        for uid in [u for u, b in self.brackets.items() if b.book == book]:
            self.cancel_bracket(uid)

    def cancel_all_entries(self) -> None:
        for uid in list(self.brackets):
            self.cancel_bracket(uid)

    def clear_position_children(self, book: str) -> None:
        for store in (self.stops, self.tps):
            tr = store.pop(book, None)
            if tr is None or self.dry_run:
                continue
            st = getattr(getattr(tr, "orderStatus", None), "status", "")
            if st not in ("Filled", "Cancelled", "Inactive", "ApiCancelled"):
                try:
                    self.ib.cancelOrder(tr.order)
                except Exception as ex:  # noqa: BLE001
                    log.warning("cancel child %s error: %s", book, ex)

    def flatten_book(self, book: str, side: int, qty: int, ref_px: float, reason: str = "eod") -> object | None:
        """Cancel protective children and exit cleanly with a marketable limit (3.0 pt cushion)."""
        self.clear_position_children(book)
        if self.dry_run:
            log.info("[DRY-RUN] flatten %s side=%d qty=%d ref=%.2f (%s)", book, side, qty, ref_px, reason)
            return None
        if not self._check_budget(1):
            return None
        exit_act = "SELL" if side > 0 else "BUY"
        lmt = self.venue.round(ref_px - side * 3.0)
        order = self._new_order(
            exit_act, qty, "LMT",
            lmtPrice=lmt,
            orderRef=make_ref(book, "flat", reason),
            transmit=True,
        )
        tr = self.ib.placeOrder(self.contract, order)
        self.orders_sent += 1
        log.info("flatten %s %s qty=%d lmt=%.2f (%s)", book, exit_act, qty, lmt, reason)
        return tr
