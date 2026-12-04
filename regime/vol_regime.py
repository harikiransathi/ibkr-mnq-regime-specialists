"""Strictly pre-open 4-Regime Volatility Classifier for Micro Nasdaq Futures (zero lookahead).

Uses prior completed trading day QQQ daily OHLC + ^VIX close with the out-of-sample 1999-2012
HAR range forecast coefficients:
  forecast_pct = -0.019 + 0.155*rng + 0.400*r5 + 0.353*r22 + 0.011*vix

Regime labels:
  - "low":            forecast < 1.15%
  - "medium":         1.15% <= forecast < 1.52%
  - "cooling_high":   forecast >= 1.52% and r5 < r22
  - "expanding_high": forecast >= 1.52% and r5 >= r22
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

log = logging.getLogger("regime")
NY = ZoneInfo("America/New_York")

QQQ_HAR_COEF = (-0.019, 0.155, 0.400, 0.353, 0.011)
DEFAULT_LOW_MAX = 1.15
DEFAULT_HIGH_MIN = 1.52


@dataclass(frozen=True)
class RegimeSnapshot:
    for_day: str
    as_of: str
    forecast_pct: float
    r5_pct: float
    r22_pct: float
    vix: float
    expanding: bool
    regime: str  # "low" | "medium" | "cooling_high" | "expanding_high"

    @property
    def label(self) -> str:
        return {
            "low": "Low Volatility",
            "medium": "Medium Volatility",
            "cooling_high": "Cooling High Volatility",
            "expanding_high": "Expanding High Volatility",
        }[self.regime]


def classify_regime(
    forecast_pct: float,
    r5_pct: float,
    r22_pct: float,
    low_max: float = DEFAULT_LOW_MAX,
    high_min: float = DEFAULT_HIGH_MIN,
) -> str:
    if forecast_pct < low_max:
        return "low"
    if forecast_pct < high_min:
        return "medium"
    return "expanding_high" if r5_pct >= r22_pct else "cooling_high"


def compute_har_forecast(rng_pct: float, r5_pct: float, r22_pct: float, vix: float) -> float:
    c = QQQ_HAR_COEF
    return c[0] + c[1] * rng_pct + c[2] * r5_pct + c[3] * r22_pct + c[4] * vix


def fetch_today_regime(
    today_str: str | None = None,
    low_max: float = DEFAULT_LOW_MAX,
    high_min: float = DEFAULT_HIGH_MIN,
) -> RegimeSnapshot | None:
    """Fetch strictly prior-day completed QQQ & ^VIX bars and classify `today_str`. Zero lookahead."""
    try:
        import yfinance as yf

        if today_str is None:
            today_str = datetime.now(NY).strftime("%Y-%m-%d")
        q = yf.download("QQQ", period="4mo", interval="1d", auto_adjust=False, progress=False)
        v = yf.download("^VIX", period="4mo", interval="1d", auto_adjust=False, progress=False)
        q.columns = [c[0] if isinstance(c, tuple) else c for c in q.columns]
        v.columns = [c[0] if isinstance(c, tuple) else c for c in v.columns]
        q = q[["Open", "High", "Low", "Close"]].dropna()
        vix = v["Close"].squeeze().dropna()

        completed = q[q.index.strftime("%Y-%m-%d") < today_str]
        if len(completed) < 23:
            log.warning("insufficient QQQ daily bars (%d) before %s", len(completed), today_str)
            return None

        rng = (completed["High"] - completed["Low"]) / completed["Open"] * 100.0
        rg = float(rng.iloc[-1])
        m5 = float(rng.rolling(5).mean().iloc[-1])
        m22 = float(rng.rolling(22).mean().iloc[-1])
        vx = float(vix.reindex(completed.index).ffill().iloc[-1])
        fc = compute_har_forecast(rg, m5, m22, vx)
        if not all(math.isfinite(x) for x in (fc, m5, m22, vx)):
            return None
        exp = bool(m5 >= m22)
        reg = classify_regime(fc, m5, m22, low_max=low_max, high_min=high_min)
        return RegimeSnapshot(
            for_day=today_str,
            as_of=completed.index[-1].strftime("%Y-%m-%d"),
            forecast_pct=round(fc, 2),
            r5_pct=round(m5, 2),
            r22_pct=round(m22, 2),
            vix=round(vx, 2),
            expanding=exp,
            regime=reg,
        )
    except Exception as ex:  # noqa: BLE001
        log.warning("fetch_today_regime failed: %s", ex)
        return None
