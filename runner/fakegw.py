"""In-memory Fake IBKR Gateway for deterministic end-to-end execution parity testing.

Mirrors real IBKR behavior:
  - 2-leg and 3-leg brackets (`parentId` auto-linking, automatic OCA cancellation of sibling on fill).
  - Enforces IBKR safety invariants: asserts NO manual `ocaGroup` on bracket children and that
    modifications to live children set `transmit=True`.
  - Worst-case intrabar execution order: Stop Loss fills BEFORE Take Profit on any bar.
  - Bar-printable fills clamped to `[bar_low, bar_high]` with 1-tick adverse slip.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from strategies.books import Venue


@dataclass
class FakeOrderStatus:
    status: str = "PreSubmitted"


@dataclass
class FakeOrder:
    action: str
    totalQuantity: int
    orderType: str
    orderId: int = 0
    parentId: int = 0
    lmtPrice: float = 0.0
    auxPrice: float = 0.0
    orderRef: str = ""
    transmit: bool = True
    tif: str = "DAY"
    outsideRth: bool = False
    account: str = ""
    ocaGroup: str = ""


@dataclass
class FakeTrade:
    order: FakeOrder
    orderStatus: FakeOrderStatus = field(default_factory=FakeOrderStatus)


class _FakeClient:
    def __init__(self) -> None:
        self._id = 1000

    def getReqId(self) -> int:
        self._id += 1
        return self._id


class FakeGateway:
    """In-memory IBKR Gateway mock supporting `OrderManager` and `SpecialistSession`."""

    def __init__(self, venue: Venue, enforce_limit_cap: bool = True) -> None:
        self.venue = venue
        self.enforce_limit_cap = enforce_limit_cap
        self.client = _FakeClient()
        self.trades: dict[int, FakeTrade] = {}
        self.fill_callback: Callable[[str, float, int, int], None] | None = None
        self.safety_violations: list[str] = []

    def placeOrder(self, contract: object, order: FakeOrder) -> FakeTrade:  # noqa: N802
        # Audit IBKR safety invariants on every live placement/modification
        if order.parentId and getattr(order, "ocaGroup", ""):
            self.safety_violations.append(f"Manual ocaGroup set on bracket child orderId={order.orderId}")
        if order.orderId in self.trades:
            existing = self.trades[order.orderId]
            if not order.transmit:
                self.safety_violations.append(f"Modification on orderId={order.orderId} missing transmit=True")
            existing.order = order
            return existing
        tr = FakeTrade(order=order, orderStatus=FakeOrderStatus(status="Submitted"))
        self.trades[order.orderId] = tr
        return tr

    def cancelOrder(self, order: FakeOrder) -> None:  # noqa: N802
        tr = self.trades.get(order.orderId)
        if tr is not None and tr.orderStatus.status not in ("Filled", "Cancelled"):
            tr.orderStatus.status = "Cancelled"
            # Cancelling a parent cancels all attached children
            for child in self.trades.values():
                if child.order.parentId == order.orderId and child.orderStatus.status not in ("Filled", "Cancelled"):
                    child.orderStatus.status = "Cancelled"

    def _clamp(self, px: float, lo: float, hi: float) -> float:
        return self.venue.round(min(max(px, lo), hi))

    def _emit_fill(self, tr: FakeTrade, px: float, bar_k: int) -> None:
        tr.orderStatus.status = "Filled"
        # Auto-OCA: if a bracket child fills, cancel sibling children sharing the same parentId
        if tr.order.parentId:
            for sib in self.trades.values():
                if sib.order.orderId != tr.order.orderId and sib.order.parentId == tr.order.parentId:
                    if sib.orderStatus.status not in ("Filled", "Cancelled"):
                        sib.orderStatus.status = "Cancelled"
        if self.fill_callback is not None:
            self.fill_callback(tr.order.orderRef, px, int(tr.order.totalQuantity), bar_k)

    def _active_parents(self) -> list[FakeTrade]:
        return [
            tr for tr in self.trades.values()
            if tr.order.parentId == 0
            and tr.orderStatus.status == "Submitted"
            and ("|ent|" in tr.order.orderRef or "|rent|" in tr.order.orderRef)
        ]

    def _active_children(self, role: str) -> list[FakeTrade]:
        out = []
        for tr in self.trades.values():
            if tr.order.parentId == 0 or tr.orderStatus.status != "Submitted":
                continue
            parent = self.trades.get(tr.order.parentId)
            if parent is None or parent.orderStatus.status != "Filled":
                continue
            if f"|{role}|" in tr.order.orderRef:
                out.append(tr)
        return out

    def _active_flattens(self) -> list[FakeTrade]:
        return [
            tr for tr in self.trades.values()
            if tr.order.parentId == 0
            and tr.orderStatus.status == "Submitted"
            and "|flat|" in tr.order.orderRef
        ]

    def process_bar(self, bar_k: int, exe_bar: tuple[int, float, float, float, float, float]) -> None:
        """Simulate intrabar fills for working entries, stops, and take-profit orders on bar `bar_k`."""
        _, o, h, l, _c, _ = exe_bar
        t = self.venue.tick

        # 1. Working parent entries
        same_bar_entry_px: dict[int, float] = {}
        same_bar_resting: set[int] = set()
        for tr in list(self._active_parents()):
            ord_ = tr.order
            side = 1 if ord_.action == "BUY" else -1
            fpx = None
            is_resting = "|rent|" in ord_.orderRef
            if ord_.orderType == "LMT" and is_resting:
                if side > 0:
                    if l > ord_.lmtPrice:
                        continue
                    raw = min(o, ord_.lmtPrice) + t
                else:
                    if h < ord_.lmtPrice:
                        continue
                    raw = max(o, ord_.lmtPrice) - t
                fpx = self._clamp(raw, l, h)
                same_bar_resting.add(ord_.orderId)
            elif ord_.orderType == "LMT":
                raw = o + side * t
                if self.enforce_limit_cap:
                    if side > 0 and raw > ord_.lmtPrice:
                        if l > ord_.lmtPrice:
                            continue
                        raw = min(raw, ord_.lmtPrice)
                    elif side < 0 and raw < ord_.lmtPrice:
                        if h < ord_.lmtPrice:
                            continue
                        raw = max(raw, ord_.lmtPrice)
                fpx = self._clamp(raw, l, h)
            elif ord_.orderType == "STP LMT":
                if side > 0:
                    if h < ord_.auxPrice:
                        continue
                    raw = max(o, ord_.auxPrice) + t
                    if self.enforce_limit_cap and raw > ord_.lmtPrice:
                        if l > ord_.lmtPrice:
                            continue
                        raw = ord_.lmtPrice
                else:
                    if l > ord_.auxPrice:
                        continue
                    raw = min(o, ord_.auxPrice) - t
                    if self.enforce_limit_cap and raw < ord_.lmtPrice:
                        if h < ord_.lmtPrice:
                            continue
                        raw = ord_.lmtPrice
                fpx = self._clamp(raw, l, h)

            if fpx is not None:
                same_bar_entry_px[ord_.orderId] = fpx
                self._emit_fill(tr, fpx, bar_k)

        # 2. Active protective Stop Loss children FIRST (worst-case precedence!)
        for tr in list(self._active_children("sl")):
            ord_ = tr.order
            exit_side = 1 if ord_.action == "BUY" else -1  # +1 means closing a SHORT, -1 means closing a LONG
            pos_side = -exit_side
            sl = ord_.auxPrice
            same_bar_px = same_bar_entry_px.get(ord_.parentId)
            if pos_side > 0 and l <= sl:
                ref = same_bar_px if same_bar_px is not None else min(o, sl)
                ex = self._clamp(min(ref, sl) - t, l, h)
                self._emit_fill(tr, ex, bar_k)
            elif pos_side < 0 and h >= sl:
                ref = same_bar_px if same_bar_px is not None else max(o, sl)
                ex = self._clamp(max(ref, sl) + t, l, h)
                self._emit_fill(tr, ex, bar_k)

        # 3. Active Take Profit children SECOND (disallowed on entry bar for passive resting limits)
        for tr in list(self._active_children("tp")):
            ord_ = tr.order
            if ord_.parentId in same_bar_resting:
                continue
            exit_side = 1 if ord_.action == "BUY" else -1
            pos_side = -exit_side
            tp = ord_.lmtPrice
            same_bar_px = same_bar_entry_px.get(ord_.parentId)
            if pos_side > 0 and h >= tp:
                ref = same_bar_px if same_bar_px is not None else o
                ex = self._clamp(max(ref, tp), l, h)
                self._emit_fill(tr, ex, bar_k)
            elif pos_side < 0 and l <= tp:
                ref = same_bar_px if same_bar_px is not None else o
                ex = self._clamp(min(ref, tp), l, h)
                self._emit_fill(tr, ex, bar_k)

    def flush_flattens_at_close(self, bar_k: int, exe_bar: tuple[int, float, float, float, float, float]) -> None:
        """Execute any bar-close flatten orders placed during `on_bar_close(bar_k)` at bar close +/- 1 tick."""
        _, _o, h, l, c, _ = exe_bar
        t = self.venue.tick
        for tr in list(self._active_flattens()):
            pos_side = 1 if tr.order.action == "SELL" else -1
            ex = self._clamp(c - pos_side * t, l, h)
            self._emit_fill(tr, ex, bar_k)
