"""Causal, bar-by-bar intraday indicators (zero lookahead).

The exact same incremental classes drive both the live IBKR runner and the historical simulator,
guaranteeing 100% backtest-live parity.
"""
from __future__ import annotations

import math


def floor_pivots(high: float, low: float, close: float, extended: bool = False) -> list[float]:
    pp = (high + low + close) / 3.0
    rng = high - low
    s3 = low - 2.0 * (high - pp)
    r3 = high + 2.0 * (pp - low)
    lv = [s3, pp - rng, 2.0 * pp - high, pp, 2.0 * pp - low, pp + rng, r3]
    if extended:
        lv += [s3 - rng, r3 + rng]
    return sorted(lv)


def floor_pivots_v2(high: float, low: float, close: float, extended: bool = False) -> list[float]:
    """Inner-band floor pivots matching the True Failed-Breakout Rejection (V2) blind validation."""
    pp = (high + low + close) / 3.0
    rng = high - low
    lv = [pp - 2.0 * (high - pp), pp - rng, 2.0 * pp - high, pp, 2.0 * pp - low, pp + rng, pp + 2.0 * (pp - low)]
    if extended:
        lv += [low - 3.0 * (high - pp), high + 3.0 * (pp - low)]
    return sorted(lv)


def hm_add(hhmm: int, minutes: int) -> int:
    m = hhmm // 100 * 60 + hhmm % 100 + minutes
    return m // 60 * 100 + m % 60


class Bars:
    """One instrument's RTH 5-minute bars for a session with causal Session VWAP and EWM ATR(14)."""

    ATR_ALPHA = 1.0 / 14.0

    def __init__(self) -> None:
        self.hhmm: list[int] = []
        self.o: list[float] = []
        self.h: list[float] = []
        self.l: list[float] = []
        self.c: list[float] = []
        self.v: list[float] = []
        self.vwap: list[float] = []
        self.atr_e: list[float] = []       # standard EWM(1/14) ATR
        self.atr_lab: list[float] = []     # strategy_lab / Book B compatible EWM ATR
        self._cum_v = 0.0
        self._cum_pv = 0.0

    def __len__(self) -> int:
        return len(self.c)

    def append(self, hhmm: int, o: float, h: float, l: float, c: float, v: float = 0.0) -> None:
        k = len(self.c)
        o, h, l, c, v = float(o), float(h), float(l), float(c), float(v)
        prev = self.c[-1] if k else c

        # Standard causal true range & EWM ATR(14)
        tr = (h - l) if k == 0 else max(h - l, abs(h - prev), abs(l - prev))
        if k == 0:
            self.atr_e.append(tr)
        else:
            self.atr_e.append((1.0 - self.ATR_ALPHA) * self.atr_e[-1] + self.ATR_ALPHA * tr)

        # Book B / PivotReversal parity EWM ATR
        tr_lab = max(h - l, abs(h - prev))
        if k == 0:
            self.atr_lab.append(tr_lab)
        else:
            w = self.atr_lab[-1]
            self.atr_lab.append((1.0 - self.ATR_ALPHA) * w + self.ATR_ALPHA * tr_lab)

        # Incremental Session VWAP (resets each session)
        tp = (h + l + c) / 3.0
        vol = max(v, 1.0)
        self._cum_v += vol
        self._cum_pv += tp * vol
        self.vwap.append(self._cum_pv / self._cum_v)

        self.hhmm.append(int(hhmm))
        self.o.append(o)
        self.h.append(h)
        self.l.append(l)
        self.c.append(c)
        self.v.append(v)


class ContinuousSuperTrend:
    """Causal continuous SuperTrend seeded from prior trading sessions' 5-minute RTH bars.

    Exact bar-for-bar match to `regime_lab_common.compute_supertrend()` when fed consecutive sessions.
    Never resets at 09:30 ET so 09:45 morning signals have full prior-session trend state.
    """

    def __init__(self, period: int = 10, multiplier: float = 2.0) -> None:
        self.period = int(period)
        self.mult = float(multiplier)
        self.alpha = 1.0 / float(self.period)
        self._count = 0
        self._prev_c = 0.0
        self._atr = 0.0
        self._upper = 0.0
        self._lower = 0.0
        self.st = 0.0
        self.direction = 1
        self.today_dir: list[int] = []
        self.today_st: list[float] = []

    def update(self, h: float, l: float, c: float, record_today: bool = False) -> int:
        h, l, c = float(h), float(l), float(c)
        hl2 = 0.5 * (h + l)
        if self._count == 0:
            tr = h - l
            self._atr = tr
            bu = hl2 + self.mult * self._atr
            bl = hl2 - self.mult * self._atr
            self._upper, self._lower = bu, bl
            self.st, self.direction = bl, 1
        else:
            tr = max(h - l, abs(h - self._prev_c), abs(l - self._prev_c))
            self._atr = (1.0 - self.alpha) * self._atr + self.alpha * tr
            bu = hl2 + self.mult * self._atr
            bl = hl2 - self.mult * self._atr
            self._upper = bu if (bu < self._upper or self._prev_c > self._upper) else self._upper
            self._lower = bl if (bl > self._lower or self._prev_c < self._lower) else self._lower
            if self.direction == 1:
                if c < self._lower:
                    self.direction = -1
                    self.st = self._upper
                else:
                    self.direction = 1
                    self.st = self._lower
            else:
                if c > self._upper:
                    self.direction = 1
                    self.st = self._lower
                else:
                    self.direction = -1
                    self.st = self._upper
        self._prev_c = c
        self._count += 1
        if record_today:
            self.today_dir.append(self.direction)
            self.today_st.append(self.st)
        return self.direction

    def seed_history(self, prior_bars: list[tuple[int, float, float, float, float, float]]) -> None:
        """Warm up SuperTrend state strictly on completed prior-session bars (< today)."""
        for _, _o, h, l, c, _v in prior_bars:
            self.update(h, l, c, record_today=False)


class ContinuousEMA15m:
    """Causal continuous 15-minute EMA(period) built from 5-minute RTH bars (zero lookahead).

    Seeded from prior completed trading sessions (< today) so midday entries have full multi-day
    EMA20 state. Exact match to `run_mnq_blind_track3.precompute_split`.
    """

    def __init__(self, period: int = 20) -> None:
        self.period = int(period)
        self.alpha = 2.0 / (self.period + 1.0)
        self.ema_val: float | None = None
        self._prev_c15: float | None = None
        self._prev_ema15: float | None = None
        self._cur_bkt: int | None = None
        self._b_close: float = 0.0
        self.today_is_15m: list[bool] = []
        self.today_ema: list[float] = []
        self.today_c15: list[float] = []
        self.today_cross: list[int] = []

    def reset_today(self) -> None:
        """Reset per-session bucket & record arrays while preserving continuous EMA state."""
        self._cur_bkt = None
        self._b_close = 0.0
        self.today_is_15m = []
        self.today_ema = []
        self.today_c15 = []
        self.today_cross = []

    def update(self, hhmm: int, c: float, record_today: bool = False) -> None:
        c = float(c)
        mins = (int(hhmm) // 100 - 9) * 60 + (int(hhmm) % 100 - 30)
        bkt = mins // 15
        if self._cur_bkt != bkt:
            self._cur_bkt = bkt
        self._b_close = c

        is_15 = (mins % 15 == 10)
        cross = 0
        if is_15:
            self.ema_val = c if self.ema_val is None else (self.alpha * c + (1.0 - self.alpha) * self.ema_val)
            if self._prev_c15 is not None and self._prev_ema15 is not None:
                if self._prev_c15 <= self._prev_ema15 and c > self.ema_val:
                    cross = 1
                elif self._prev_c15 >= self._prev_ema15 and c < self.ema_val:
                    cross = -1
            self._prev_c15 = c
            self._prev_ema15 = self.ema_val

        if record_today:
            self.today_is_15m.append(is_15)
            self.today_ema.append(self.ema_val if self.ema_val is not None else c)
            self.today_c15.append(self._prev_c15 if self._prev_c15 is not None else c)
            self.today_cross.append(cross)

    def seed_history(self, prior_bars: list[tuple[int, float, float, float, float, float]]) -> None:
        """Warm up 15-minute EMA strictly on completed prior-session bars (< today)."""
        prev_hm = -1
        for hm, _o, _h, _l, c, _v in prior_bars:
            if hm < prev_hm:
                self._cur_bkt = None
            prev_hm = hm
            self.update(hm, c, record_today=False)
        self.reset_today()
