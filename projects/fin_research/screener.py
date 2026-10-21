"""Stock screener with composable filters and a multi-factor score."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .market import Market, snapshot


class ScreenCriteria(BaseModel):
    sectors: list[str] = []
    max_pe: float | None = None
    min_revenue_growth: float | None = None
    min_dividend_yield: float | None = None
    max_debt_to_equity: float | None = None
    min_price: float = 5.0  # excludes penny stocks
    uptrend_only: bool = False
    max_volatility: float | None = None


def score(s: dict[str, Any]) -> float:
    """Blend of value, growth, quality, momentum and risk (each roughly 0-1)."""
    value = max(0.0, 1 - s["pe"] / 60) if s["pe"] > 0 else 0.0
    growth = min(max(s["revenue_growth"], 0) / 0.4, 1)
    quality = min(max(s["profit_margin"], 0) / 0.3, 1)
    momentum = min(max(s["return_6m"] + 0.2, 0) / 0.6, 1)
    risk = max(0.0, 1 - s["volatility"] / 0.8)
    return round(100 * (0.2 * value + 0.25 * growth + 0.2 * quality + 0.2 * momentum + 0.15 * risk), 1)


def screen(market: Market, c: ScreenCriteria | None = None, top: int = 10) -> list[dict[str, Any]]:
    c = c or ScreenCriteria()
    out = []
    for t in market.tickers():
        s = snapshot(market, t)
        if c.sectors and s["sector"] not in c.sectors:
            continue
        if c.max_pe is not None and (s["pe"] <= 0 or s["pe"] > c.max_pe):
            continue
        if c.min_revenue_growth is not None and s["revenue_growth"] < c.min_revenue_growth:
            continue
        if c.min_dividend_yield is not None and s["dividend_yield"] < c.min_dividend_yield:
            continue
        if c.max_debt_to_equity is not None and s["debt_to_equity"] > c.max_debt_to_equity:
            continue
        if s["price"] < c.min_price:
            continue
        if c.uptrend_only and s["trend"] != "uptrend":
            continue
        if c.max_volatility is not None and s["volatility"] > c.max_volatility:
            continue
        s["score"] = score(s)
        out.append(s)
    return sorted(out, key=lambda x: -x["score"])[:top]
