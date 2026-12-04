"""Bar-close state machines for Micro Nasdaq 4-Regime Specialists (zero lookahead).

The EXACT same book classes drive both `backtest/sim.py` and `runner/trader.py`:
  1. VWAPBounceBook     (Low Volatility):       Session VWAP Trend Pullback Bounce
  2. STVWAPBook         (Medium Volatility):    Continuous SuperTrend(10, 2.0) + Session VWAP Breakout
  3. PivotReversalBook  (Cooling High Vol):     Nasdaq Pivot Reversal (Fixed Bracket)
  4. FinalHourBook      (Expanding High Vol):   Final-Hour Institutional Momentum
  5. TrueRejectionBook  (Expanding High Wave3): True Failed-Breakout Rejection (disabled in Wave 1)

Driver contract per bar k:
  1. Append closed bar k to `book.sig` and `book.exe` (via `book.on_new_bar(sig_bar, exe_bar)` or directly).
  2. Report any entry fill (`on_entry_fill`) and protective-stop / take-profit fill (`on_exit`) on bar k.
  3. Call `book.on_bar_close(k)`; if it returns `"flatten"`, close the open position and call `on_exit(..., "eod")`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .indicators import Bars, ContinuousEMA15m, ContinuousSuperTrend, hm_add


@dataclass(frozen=True)
class Venue:
    tick: float = 0.25
    pv: float = 2.0
    fee_fixed: float = 1.24

    def round(self, px: float) -> float:
        return round(round(px / self.tick) * self.tick, 6)

    def fees(self, qty: int) -> float:
        return self.fee_fixed * qty


@dataclass
class Entry:
    uid: str
    side: int                      # +1 long, -1 short
    trigger: float                 # stop trigger (or reference price for LMT)
    limit: float                   # limit cap (never MKT)
    qty: int
    first_bar: int
    last_bar: int
    stop0: float                   # initial protective stop before actual fill is known
    meta: dict = field(default_factory=dict)


@dataclass
class Position:
    side: int
    qty: int
    entry: float
    fill_bar: int
    sl: float
    tp: float | None = None
    best: float = 0.0
    meta: dict = field(default_factory=dict)


class SpecialistBook:
    name = "?"
    regime = "?"

    def __init__(self, venue: Venue, day: str, name: str, regime: str, qty: int = 1) -> None:
        self.venue = venue
        self.day = day
        self.name = name
        self.regime = regime
        self.qty = int(qty)
        self.sig = Bars()
        self.exe = Bars()
        self.entries: list[Entry] = []
        self.pos: Position | None = None
        self.trades: list[dict] = []
        self.allow_entries = True

    def stop_price(self) -> float | None:
        return None if self.pos is None else self.pos.sl

    def tp_price(self) -> float | None:
        return None if self.pos is None else self.pos.tp

    def _hm(self, k: int) -> int:
        hh = self.exe.hhmm
        return hh[k] if k < len(hh) else hm_add(hh[-1] if hh else 925, 5 * (k - len(hh) + 1))

    def _record_exit(self, k: int, px: float, reason: str, **extra) -> dict:
        p = self.pos
        assert p is not None
        pnl = p.side * (px - p.entry) * self.venue.pv * p.qty - self.venue.fees(p.qty)
        tr = dict(
            day=self.day,
            book=self.name,
            regime=self.regime,
            side=p.side,
            t_in=self._hm(p.fill_bar),
            t_out=self._hm(k),
            entry=p.entry,
            exit=px,
            qty=p.qty,
            reason=reason,
            pnl=round(pnl, 4),
            **p.meta,
            **extra,
        )
        self.trades.append(tr)
        self.pos = None
        return tr

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        raise NotImplementedError

    def on_exit(self, k: int, px: float, reason: str) -> dict:
        return self._record_exit(k, px, reason)

    def on_bar_close(self, k: int) -> str | None:
        raise NotImplementedError


# ================================================================================================
# 1. Low Volatility (< 1.15%): Session VWAP Trend Pullback Bounce (Stage-2 Plateau Center)
# ================================================================================================

@dataclass(frozen=True)
class VWAPBounceParams:
    first_entry: int = 1000
    last_entry: int = 1130
    exit_by: int = 1300
    min_peak_move_pct: float = 0.25
    stop_loss_usd: float = 150.0
    take_profit_usd: float = 200.0
    max_trades: int = 1
    limit_offset_pts: float = 2.0


class VWAPBounceBook(SpecialistBook):
    """Low Volatility specialist: buy/sell pullback touching Session VWAP after >=0.25% move from open."""

    def __init__(self, prm: VWAPBounceParams, venue: Venue, day: str, name: str = "low_vwap_bounce", qty: int = 1) -> None:
        super().__init__(venue, day, name=name, regime="low", qty=qty)
        self.prm = prm
        self._hi_sf = -1e18
        self._lo_sf = 1e18

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        sl = self.venue.round(px - e.side * (self.prm.stop_loss_usd / self.venue.pv))
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0)})
        self.entries = []

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None
        prev_hi, prev_lo = self._hi_sf, self._lo_sf
        self._hi_sf = max(self._hi_sf, s.h[k])
        self._lo_sf = min(self._lo_sf, s.l[k])

        hm = s.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if not self.allow_entries or len(self.trades) >= prm.max_trades or k < 5:
            return None
        if hm < prm.first_entry or hm > prm.last_entry:
            return None
        open0 = s.o[0]
        if open0 <= 0:
            return None

        up_move = (prev_hi / open0 - 1.0) * 100.0
        dn_move = (1.0 - prev_lo / open0) * 100.0
        vw = s.vwap[k]
        o, h, l, c = s.o[k], s.h[k], s.l[k], s.c[k]

        side = 0
        if up_move >= prm.min_peak_move_pct and l <= vw and c > vw and c > o:
            side = 1
        elif dn_move >= prm.min_peak_move_pct and h >= vw and c < vw and c < o:
            side = -1
        if not side:
            return None

        ref = x.c[k]
        lmt = self.venue.round(ref + side * prm.limit_offset_pts)
        sl0 = self.venue.round(ref - side * (prm.stop_loss_usd / self.venue.pv))
        tp0 = self.venue.round(ref + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
        self.entries = [Entry(
            uid=f"{self.name}-{self.day}-{hm:04d}",
            side=side,
            trigger=ref,
            limit=lmt,
            qty=self.qty,
            first_bar=k + 1,
            last_bar=k + 1,
            stop0=sl0,
            meta={"order_type": "LMT", "sig_hm": hm, "tp_px": tp0},
        )]
        return None


# ================================================================================================
# 2. Medium Volatility (1.15% - 1.52%): Continuous SuperTrend(10, 2.0) + Session VWAP Breakout
# ================================================================================================

@dataclass(frozen=True)
class STVWAPParams:
    st_period: int = 10
    st_multiplier: float = 2.0
    first_entry: int = 945          # entry bar earliest hhmm (signal bar + 5m)
    last_entry: int = 1130          # entry bar latest hhmm
    exit_by: int = 1300
    stop_loss_usd: float = 275.0
    take_profit_usd: float = 325.0
    max_trades: int = 2
    stop_limit_offset_pts: float = 2.0


class STVWAPBook(SpecialistBook):
    """Medium Volatility Wave-1 Star: Continuous ST(10, 2.0) aligned with Session VWAP -> stop-break of bar H/L."""

    def __init__(
        self,
        prm: STVWAPParams,
        venue: Venue,
        day: str,
        st_state: ContinuousSuperTrend | None = None,
        name: str = "medium_st_vwap",
        qty: int = 1,
    ) -> None:
        super().__init__(venue, day, name=name, regime="medium", qty=qty)
        self.prm = prm
        self.st = st_state if st_state is not None else ContinuousSuperTrend(prm.st_period, prm.st_multiplier)
        # Continuous trend STATE carries over from prior sessions, but the per-bar record is today-only
        self.st.today_dir = []
        self.st.today_st = []
        self._st_bars_seen = 0
        self._last_exit_bar = -1

    def _sync_st(self, k: int) -> None:
        while self._st_bars_seen <= k:
            i = self._st_bars_seen
            self.st.update(self.sig.h[i], self.sig.l[i], self.sig.c[i], record_today=True)
            self._st_bars_seen += 1

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        sl = self.venue.round(px - e.side * (self.prm.stop_loss_usd / self.venue.pv))
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0)})
        self.entries = []

    def on_exit(self, k: int, px: float, reason: str) -> dict:
        self._last_exit_bar = k
        return super().on_exit(k, px, reason)

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None
        self._sync_st(k)

        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if not self.allow_entries or len(self.trades) >= prm.max_trades or k < 1 or k <= self._last_exit_bar:
            return None

        ent_hm = hm_add(hm, 5)
        if ent_hm < prm.first_entry or ent_hm > prm.last_entry:
            return None

        d_now = self.st.today_dir[k]
        c = s.c[k]
        vw = s.vwap[k]
        side = 1 if (d_now == 1 and c > vw) else (-1 if (d_now == -1 and c < vw) else 0)
        if not side:
            return None

        trig = self.venue.round(x.h[k] + self.venue.tick if side > 0 else x.l[k] - self.venue.tick)
        lmt = self.venue.round(trig + side * prm.stop_limit_offset_pts)
        sl0 = self.venue.round(trig - side * (prm.stop_loss_usd / self.venue.pv))
        tp0 = self.venue.round(trig + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
        self.entries = [Entry(
            uid=f"{self.name}-{self.day}-{hm:04d}-{'L' if side > 0 else 'S'}",
            side=side,
            trigger=trig,
            limit=lmt,
            qty=self.qty,
            first_bar=k + 1,
            last_bar=k + 1,
            stop0=sl0,
            meta={"order_type": "STP_LMT", "sig_hm": hm, "tp_px": tp0},
        )]
        return None


# ================================================================================================
# 3. Cooling High Volatility (>= 1.52%, Cooling): Nasdaq Pivot Reversal (Fixed Bracket)
# ================================================================================================

@dataclass(frozen=True)
class PivotReversalParams:
    first_entry: int = 935
    last_entry: int = 1130
    exit_by: int = 1300
    buffer_pts: float = 2.0
    limit_offset_pts: float = 2.0
    stop_atr: float = 2.5
    stop_loss_usd: float = 300.0
    take_profit_usd: float = 200.0
    max_trades: int = 4
    max_losses: int = 2
    skip_with_gap_pct: float = 0.30
    skip_with_gap_first_only: bool = True
    or_gate: bool = True
    min_ticks: int = 4


class PivotReversalBook(SpecialistBook):
    """Cooling High Volatility specialist: bar closes back across a floor pivot it closed beyond on prior bar."""

    def __init__(
        self,
        prm: PivotReversalParams,
        venue: Venue,
        day: str,
        levels: list[float],
        prev_close: float | None = None,
        name: str = "cooling_pivot_reversal",
        qty: int = 1,
    ) -> None:
        super().__init__(venue, day, name=name, regime="cooling_high", qty=qty)
        self.prm = prm
        self.levels = sorted(levels)
        self.prev_close = prev_close
        self.losses = 0

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        risk_pts = e.meta["risk_pts"]
        sl = self.venue.round(px - e.side * risk_pts)
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0), "level": e.meta.get("level")})
        self.entries = []

    def on_exit(self, k: int, px: float, reason: str) -> dict:
        tr = super().on_exit(k, px, reason)
        if tr["pnl"] < 0:
            self.losses += 1
        return tr

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None

        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if not self.allow_entries or k < 1 or len(self.trades) >= prm.max_trades or self.losses >= prm.max_losses:
            return None

        ent_hm = hm_add(hm, 5)
        if ent_hm < prm.first_entry or ent_hm > prm.last_entry:
            return None

        # Opening range gate after 10:00
        orh, orl = None, None
        if prm.or_gate and hm >= 1000:
            or_idx = [i for i in range(k + 1) if s.hhmm[i] < 1000]
            if len(or_idx) >= 6:
                orh = max(s.h[i] for i in or_idx)
                orl = min(s.l[i] for i in or_idx)

        # Overnight gap direction filter
        gap_pct = 0.0
        if prm.skip_with_gap_pct > 0 and self.prev_close and self.prev_close > 0:
            if not prm.skip_with_gap_first_only or len(self.trades) == 0:
                gap_pct = (s.o[0] / self.prev_close - 1.0) * 100.0

        c_prev, h_cur, l_cur, c_cur = s.c[k - 1], s.h[k], s.l[k], s.c[k]
        cands: list[tuple[int, float, float]] = []
        for lv in self.levels:
            if c_cur < lv <= h_cur and c_prev > lv:
                cands.append((-1, self.venue.round(x.l[k] - prm.buffer_pts), lv))
            elif c_cur > lv >= l_cur and c_prev < lv:
                cands.append((1, self.venue.round(x.h[k] + prm.buffer_pts), lv))
        if not cands:
            return None

        if prm.skip_with_gap_pct > 0 and abs(gap_pct) >= prm.skip_with_gap_pct:
            cands = [cd for cd in cands if cd[0] * gap_pct <= 0]
            if not cands:
                return None
        if orh is not None:
            cands = [cd for cd in cands if not ((cd[0] < 0 and c_cur > orh) or (cd[0] > 0 and c_cur < orl))]
            if not cands:
                return None

        cap_pts = prm.stop_loss_usd / self.venue.pv
        risk_pts = min(max(prm.stop_atr * x.atr_lab[k], prm.min_ticks * self.venue.tick), cap_pts)

        for idx_c, (side, trig, hit_lv) in enumerate(cands):
            lmt = self.venue.round(trig + side * prm.limit_offset_pts)
            sl0 = self.venue.round(trig - side * risk_pts)
            tp0 = self.venue.round(trig + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
            self.entries.append(Entry(
                uid=f"{self.name}-{self.day}-{hm:04d}-{idx_c}",
                side=side,
                trigger=trig,
                limit=lmt,
                qty=self.qty,
                first_bar=k + 1,
                last_bar=k + 1,
                stop0=sl0,
                meta={"order_type": "STP_LMT", "sig_hm": hm, "level": hit_lv, "risk_pts": risk_pts, "tp_px": tp0},
            ))
        return None


# ================================================================================================
# 4A. Expanding High Volatility (>= 1.52%, Expanding): Final-Hour Institutional Momentum (Book E)
# ================================================================================================

@dataclass(frozen=True)
class FinalHourParams:
    signal_hm: int = 1455
    exit_by: int = 1550
    min_ret_pct: float = 0.35
    stop_loss_usd: float = 250.0
    take_profit_usd: float = 0.0
    limit_offset_pts: float = 2.0


class FinalHourBook(SpecialistBook):
    """Expanding High Volatility Final-Hour specialist (Gao et al.): first-30m and day return agree."""

    def __init__(self, prm: FinalHourParams, venue: Venue, day: str, prev_close: float, name: str = "expanding_final_hour", qty: int = 1) -> None:
        super().__init__(venue, day, name=name, regime="expanding_high", qty=qty)
        self.prm = prm
        self.prev_close = float(prev_close)
        self._fired = False

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        sl = self.venue.round(px - e.side * (self.prm.stop_loss_usd / self.venue.pv))
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0)})
        self.entries = []

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None

        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if self._fired or not self.allow_entries or hm != prm.signal_hm or self.prev_close <= 0:
            return None

        or_idx = [i for i in range(k + 1) if s.hhmm[i] < 1000]
        if len(or_idx) < 6 or s.o[or_idx[0]] <= 0:
            return None
        or_ret = (s.c[or_idx[-1]] / s.o[or_idx[0]] - 1.0) * 100.0
        day_ret = (s.c[k] / self.prev_close - 1.0) * 100.0
        if abs(or_ret) < prm.min_ret_pct or abs(day_ret) < prm.min_ret_pct or (or_ret * day_ret <= 0):
            return None

        self._fired = True
        side = 1 if day_ret > 0 else -1
        ref = x.c[k]
        lmt = self.venue.round(ref + side * prm.limit_offset_pts)
        sl0 = self.venue.round(ref - side * (prm.stop_loss_usd / self.venue.pv))
        tp0 = self.venue.round(ref + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
        self.entries = [Entry(
            uid=f"{self.name}-{self.day}-{hm:04d}",
            side=side,
            trigger=ref,
            limit=lmt,
            qty=self.qty,
            first_bar=k + 1,
            last_bar=k + 1,
            stop0=sl0,
            meta={"order_type": "LMT", "sig_hm": hm, "tp_px": tp0, "or_ret": round(or_ret, 3), "day_ret": round(day_ret, 3)},
        )]
        return None


# ================================================================================================
# 4B. Expanding High Volatility Wave-3 Optional: True Failed-Breakout Rejection (Disabled in Wave 1)
# ================================================================================================

@dataclass(frozen=True)
class TrueRejectionParams:
    first_entry: int = 935
    last_entry: int = 1015
    exit_by: int = 1300
    max_fail_bars: int = 3
    min_body_frac: float = 0.40
    buffer_pts: float = 2.0
    limit_offset_pts: float = 2.0
    stop_atr: float = 2.5
    stop_loss_usd: float = 250.0
    take_profit_usd: float = 275.0
    max_trades: int = 4
    max_losses: int = 2
    skip_with_gap_pct: float = 0.0
    gap_mode: str = "none"          # "none" | "first_trade_only" | "until_loss" | "all_day"
    or_gate: bool = True
    min_ticks: int = 4


class TrueRejectionBook(SpecialistBook):
    """True Failed-Breakout Rejection: fresh pivot breakout fails back across within `max_fail_bars`."""

    def __init__(
        self,
        prm: TrueRejectionParams,
        venue: Venue,
        day: str,
        levels: list[float],
        prev_close: float | None = None,
        regime: str = "expanding_high",
        name: str = "expanding_true_rejection",
        qty: int = 1,
    ) -> None:
        super().__init__(venue, day, name=name, regime=regime, qty=qty)
        self.prm = prm
        self.levels = sorted(levels)
        self.prev_close = prev_close
        self.losses = 0
        self._last_exit_bar = -1

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        risk_pts = e.meta["risk_pts"]
        sl = self.venue.round(px - e.side * risk_pts)
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0), "level": e.meta.get("level")})
        self.entries = []

    def on_exit(self, k: int, px: float, reason: str) -> dict:
        self._last_exit_bar = k
        tr = super().on_exit(k, px, reason)
        if tr["pnl"] < 0:
            self.losses += 1
        return tr

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None

        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if not self.allow_entries or k < 1 or k <= self._last_exit_bar or len(self.trades) >= prm.max_trades or self.losses >= prm.max_losses:
            return None

        ent_hm = hm_add(hm, 5)
        if ent_hm < prm.first_entry or ent_hm > prm.last_entry or hm >= prm.exit_by:
            return None

        so, sh, sl_s, sc = s.o[k], s.h[k], s.l[k], s.c[k]
        rng_b = sh - sl_s
        if rng_b <= 0:
            return None
        bull_body = (sc > so) and ((sc - so) / rng_b >= prm.min_body_frac) if prm.min_body_frac > 0 else True
        bear_body = (sc < so) and ((so - sc) / rng_b >= prm.min_body_frac) if prm.min_body_frac > 0 else True

        prev_sc = s.c[k - 1]
        cands: list[tuple[int, float, float]] = []
        for lv in self.levels:
            if prev_sc > lv > sc and sh >= lv and bear_body:
                found = False
                for b in range(max(1, k - prm.max_fail_bars), k):
                    if s.c[b - 1] < lv < s.c[b] and all(s.c[j] > lv for j in range(b, k)):
                        found = True
                        break
                if found:
                    cands.append((-1, self.venue.round(x.l[k] - prm.buffer_pts), lv))
            elif prev_sc < lv < sc and sl_s <= lv and bull_body:
                found = False
                for b in range(max(1, k - prm.max_fail_bars), k):
                    if s.c[b - 1] > lv > s.c[b] and all(s.c[j] < lv for j in range(b, k)):
                        found = True
                        break
                if found:
                    cands.append((1, self.venue.round(x.h[k] + prm.buffer_pts), lv))
        if not cands:
            return None

        if prm.gap_mode != "none" and prm.skip_with_gap_pct > 0 and self.prev_close and self.prev_close > 0:
            gap_pct = (s.o[0] / self.prev_close - 1.0) * 100.0
            if abs(gap_pct) >= prm.skip_with_gap_pct:
                apply_skip = (
                    (prm.gap_mode == "all_day")
                    or (prm.gap_mode == "first_trade_only" and len(self.trades) == 0)
                    or (prm.gap_mode == "until_loss" and self.losses == 0)
                )
                if apply_skip:
                    cands = [cd for cd in cands if cd[0] * gap_pct <= 0]
                    if not cands:
                        return None

        if prm.or_gate and hm >= 1000:
            or_idx = [i for i in range(k + 1) if s.hhmm[i] < 1000]
            if len(or_idx) >= 6:
                orh = max(s.h[i] for i in or_idx)
                orl = min(s.l[i] for i in or_idx)
                cands = [cd for cd in cands if not ((cd[0] < 0 and sc > orh) or (cd[0] > 0 and sc < orl))]
                if not cands:
                    return None

        by_side: dict[int, tuple[int, float, float]] = {}
        for cd in cands:
            by_side.setdefault(cd[0], cd)

        cap_pts = prm.stop_loss_usd / self.venue.pv
        risk_pts = min(max(prm.stop_atr * x.atr_e[k], prm.min_ticks * self.venue.tick), cap_pts)
        for side, trig, hit_lv in by_side.values():
            lmt = self.venue.round(trig + side * prm.limit_offset_pts)
            sl0 = self.venue.round(trig - side * risk_pts)
            tp0 = self.venue.round(trig + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
            self.entries.append(Entry(
                uid=f"{self.name}-{self.day}-{hm:04d}-{'L' if side > 0 else 'S'}",
                side=side,
                trigger=trig,
                limit=lmt,
                qty=self.qty,
                first_bar=k + 1,
                last_bar=k + 1,
                stop0=sl0,
                meta={"order_type": "STP_LMT", "sig_hm": hm, "level": hit_lv, "risk_pts": risk_pts, "tp_px": tp0},
            ))
        return None


# ================================================================================================
# 5. Wave 2 — Low Volatility Midday: 15-Minute EMA20 Pullback Resting Limit
# ================================================================================================

@dataclass(frozen=True)
class EMA15mPullbackParams:
    ema_period: int = 20
    first_entry: int = 1130
    last_entry: int = 1430
    exit_by: int = 1500             # CRITICAL: strictly exit by 15:00 ET (never hold to 15:45!)
    stop_loss_usd: float = 300.0
    take_profit_usd: float = 450.0
    max_trades: int = 2


class EMA15mPullbackBook(SpecialistBook):
    """Low Volatility Midday specialist: resting limit pullback to continuous 15-minute EMA(20)."""

    def __init__(
        self,
        prm: EMA15mPullbackParams,
        venue: Venue,
        day: str,
        ema_state: ContinuousEMA15m | None = None,
        name: str = "low_ema15m_midday",
        qty: int = 1,
    ) -> None:
        super().__init__(venue, day, name=name, regime="low", qty=qty)
        self.prm = prm
        self.ema = ema_state if ema_state is not None else ContinuousEMA15m(prm.ema_period)
        self.ema.reset_today()
        self._bars_seen = 0
        self._armed = 0
        self._used_arm = False
        self._last_exit_bar = -1

    def _sync_ema(self, k: int) -> None:
        while self._bars_seen <= k:
            i = self._bars_seen
            self.ema.update(self.sig.hhmm[i], self.sig.c[i], record_today=True)
            if i >= 2 and self.ema.today_is_15m[i]:
                cr = self.ema.today_cross[i]
                if cr != 0:
                    self._armed = cr
                    self._used_arm = False
                else:
                    c15 = self.ema.today_c15[i]
                    e15 = self.ema.today_ema[i]
                    new_side = 1 if c15 > e15 else (-1 if c15 < e15 else 0)
                    if new_side != self._armed:
                        self._armed = new_side
                        self._used_arm = False
            self._bars_seen += 1

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        self._used_arm = True
        sl = self.venue.round(px - e.side * (self.prm.stop_loss_usd / self.venue.pv))
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0)})
        self.entries = []

    def on_exit(self, k: int, px: float, reason: str) -> dict:
        self._last_exit_bar = k
        return super().on_exit(k, px, reason)

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None
        self._sync_ema(k)

        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if not self.allow_entries or k < 2 or k <= self._last_exit_bar or len(self.trades) >= prm.max_trades:
            return None

        ent_hm = hm_add(hm, 5)
        if ent_hm < prm.first_entry or ent_hm > prm.last_entry or self._armed == 0 or self._used_arm:
            return None

        e_lvl = self.ema.today_ema[k]
        sc = s.c[k]
        if not ((self._armed == 1 and sc > e_lvl) or (self._armed == -1 and sc < e_lvl)):
            return None
        if sc <= 0:
            return None

        rk = x.c[k] / sc
        lim = self.venue.round(e_lvl * rk)
        side = self._armed
        sl0 = self.venue.round(lim - side * (prm.stop_loss_usd / self.venue.pv))
        tp0 = self.venue.round(lim + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
        self.entries = [Entry(
            uid=f"{self.name}-{self.day}-{hm:04d}-{'L' if side > 0 else 'S'}",
            side=side,
            trigger=lim,
            limit=lim,
            qty=self.qty,
            first_bar=k + 1,
            last_bar=k + 1,
            stop0=sl0,
            meta={"order_type": "RESTING_LMT", "sig_hm": hm, "tp_px": tp0},
        )]
        return None


# ================================================================================================
# 6. Wave 2 — Low Volatility Final Hour: Late-Day Mean-Reversion Fade
# ================================================================================================

@dataclass(frozen=True)
class LateDayFadeParams:
    signal_hm: int = 1355           # bar close at 14:00 ET triggers fade
    exit_by: int = 1555
    min_ret_pct: float = 0.25
    stop_loss_usd: float = 175.0
    take_profit_usd: float = 125.0
    limit_offset_pts: float = 2.0


class LateDayFadeBook(SpecialistBook):
    """Low Volatility Final-Hour specialist: fade day return >= 0.25% from 14:00 ET to 15:55 ET."""

    def __init__(
        self,
        prm: LateDayFadeParams,
        venue: Venue,
        day: str,
        prev_close: float,
        name: str = "low_late_fade",
        qty: int = 1,
    ) -> None:
        super().__init__(venue, day, name=name, regime="low", qty=qty)
        self.prm = prm
        self.prev_close = float(prev_close)
        self._fired = False

    def on_entry_fill(self, k: int, e: Entry, px: float, qty: int) -> None:
        sl = self.venue.round(px - e.side * (self.prm.stop_loss_usd / self.venue.pv))
        tp = self.venue.round(px + e.side * (self.prm.take_profit_usd / self.venue.pv)) if self.prm.take_profit_usd > 0 else None
        self.pos = Position(e.side, qty, px, k, sl, tp=tp, best=px, meta={"sig_hm": e.meta.get("sig_hm", 0)})
        self.entries = []

    def on_bar_close(self, k: int) -> str | None:
        prm, s, x = self.prm, self.sig, self.exe
        self.entries = []
        if k >= len(s) or k >= len(x):
            return None
        hm = x.hhmm[k]
        if self.pos is not None:
            return "flatten" if hm >= prm.exit_by else None
        if self._fired or not self.allow_entries or hm != prm.signal_hm or self.prev_close <= 0:
            return None

        day_ret = (s.c[k] / self.prev_close - 1.0) * 100.0
        if abs(day_ret) < prm.min_ret_pct:
            return None

        self._fired = True
        side = -1 if day_ret > 0 else 1  # fade the day's drift
        ref = x.c[k]
        lmt = self.venue.round(ref + side * prm.limit_offset_pts)
        sl0 = self.venue.round(ref - side * (prm.stop_loss_usd / self.venue.pv))
        tp0 = self.venue.round(ref + side * (prm.take_profit_usd / self.venue.pv)) if prm.take_profit_usd > 0 else None
        self.entries = [Entry(
            uid=f"{self.name}-{self.day}-{hm:04d}",
            side=side,
            trigger=ref,
            limit=lmt,
            qty=self.qty,
            first_bar=k + 1,
            last_bar=k + 1,
            stop0=sl0,
            meta={"order_type": "LMT", "sig_hm": hm, "tp_px": tp0, "day_ret": round(day_ret, 3)},
        )]
        return None
