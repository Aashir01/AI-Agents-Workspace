"""Market data + analytics.

``SampleMarket`` is a deterministic offline market of fictional companies (seeded
price paths, fundamentals and news) so everything runs without data licences.
``YFinanceMarket`` uses real data when the optional ``yfinance`` package is installed.
Both implement the same small interface used by the screener, agents and alerts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

import numpy as np

SAMPLE_COMPANIES = {
    # ticker: (name, sector, pe, rev_growth, margin, dividend_yield, debt_to_equity, drift, vol, start)
    "NOVA": ("Nova Robotics", "Technology", 38.0, 0.31, 0.18, 0.0, 0.2, 0.0012, 0.028, 84.0),
    "QBIT": ("Qubit Systems", "Technology", 95.0, 0.55, -0.05, 0.0, 0.4, 0.0016, 0.045, 41.0),
    "CLDX": ("Cloudex Software", "Technology", 27.0, 0.19, 0.24, 0.004, 0.3, 0.0006, 0.019, 152.0),
    "MEDI": ("Medigen Therapeutics", "Healthcare", 22.0, 0.12, 0.21, 0.011, 0.5, 0.0004, 0.017, 63.0),
    "CURA": ("Cura Health Networks", "Healthcare", 14.0, 0.06, 0.09, 0.027, 0.9, -0.0003, 0.013, 48.0),
    "GRID": ("GridPower Utilities", "Utilities", 16.0, 0.03, 0.14, 0.041, 1.3, 0.0002, 0.009, 71.0),
    "SOLR": ("Solaris Energy", "Energy", 19.0, 0.24, 0.11, 0.008, 0.7, 0.0009, 0.031, 29.0),
    "PETR": ("Petra Oil & Gas", "Energy", 8.5, -0.04, 0.16, 0.058, 0.6, -0.0006, 0.018, 55.0),
    "BNKX": ("BankEx Financial", "Financials", 10.5, 0.07, 0.29, 0.034, 2.1, 0.0003, 0.014, 39.0),
    "SHOP2": ("ShopWave Commerce", "Consumer", 45.0, 0.27, 0.07, 0.0, 0.4, 0.0010, 0.030, 118.0),
    "BRWX": ("Brewster Beverages", "Consumer", 21.0, 0.04, 0.17, 0.029, 0.8, 0.0001, 0.011, 92.0),
    "PNNY": ("Penny Mining Corp", "Materials", 4.0, -0.20, -0.12, 0.0, 3.5, -0.0015, 0.060, 1.9),
}

SAMPLE_NEWS = {
    "NOVA": [("2026-10-18", "Nova Robotics wins $400M warehouse automation contract", "positive"),
             ("2026-10-02", "Nova Robotics raises full-year revenue guidance", "positive")],
    "QBIT": [("2026-10-15", "Qubit Systems delays commercial quantum chip to 2027", "negative"),
             ("2026-09-30", "Analysts question Qubit's cash runway", "negative")],
    "CLDX": [("2026-10-10", "Cloudex launches AI agent platform for enterprises", "positive")],
    "MEDI": [("2026-10-12", "Medigen's diabetes drug meets Phase 3 endpoint", "positive")],
    "CURA": [("2026-10-08", "Cura Health faces regulatory probe over billing", "negative")],
    "SOLR": [("2026-10-05", "Solaris Energy expands battery storage capacity", "positive")],
    "PETR": [("2026-10-16", "Petra Oil cuts capex as crude prices fall", "negative")],
    "SHOP2": [("2026-10-11", "ShopWave holiday outlook beats expectations", "positive")],
}


@dataclass
class Fundamentals:
    ticker: str
    name: str
    sector: str
    pe: float
    revenue_growth: float
    profit_margin: float
    dividend_yield: float
    debt_to_equity: float
    market_cap_b: float


class Market(Protocol):
    def tickers(self) -> list[str]: ...
    def history(self, ticker: str, days: int = 260) -> np.ndarray: ...
    def fundamentals(self, ticker: str) -> Fundamentals: ...
    def news(self, ticker: str) -> list[dict[str, str]]: ...


class SampleMarket:
    """Deterministic synthetic market (fictional tickers - not real securities)."""

    def __init__(self, seed: int = 7, days: int = 400, as_of: date | None = None) -> None:
        self.as_of = as_of or date(2026, 10, 20)
        rng = np.random.default_rng(seed)
        self._prices: dict[str, np.ndarray] = {}
        for t, (_n, _s, _pe, _g, _m, _d, _de, drift, vol, start) in SAMPLE_COMPANIES.items():
            rets = rng.normal(drift, vol, days)
            self._prices[t] = np.round(start * np.exp(np.cumsum(rets)), 2)
        self._override: dict[str, float] = {}

    def tickers(self) -> list[str]:
        return list(SAMPLE_COMPANIES)

    def _check(self, ticker: str) -> str:
        t = ticker.upper()
        if t not in SAMPLE_COMPANIES:
            raise ValueError(f"unknown ticker {ticker}; available: {', '.join(SAMPLE_COMPANIES)}")
        return t

    def history(self, ticker: str, days: int = 260) -> np.ndarray:
        t = self._check(ticker)
        p = self._prices[t][-days:].copy()
        if t in self._override:
            p[-1] = self._override[t]
        return p

    def set_price(self, ticker: str, price: float) -> None:
        """Simulate a price move (used by alert demos/tests)."""
        self._override[self._check(ticker)] = price

    def fundamentals(self, ticker: str) -> Fundamentals:
        t = self._check(ticker)
        n, s, pe, g, m, d, de, *_ = SAMPLE_COMPANIES[t]
        price = float(self.history(t)[-1])
        shares_m = {"PNNY": 300}.get(t, 500 + 37 * len(n))
        return Fundamentals(t, n, s, pe, g, m, d, de, round(price * shares_m / 1000, 1))

    def news(self, ticker: str) -> list[dict[str, str]]:
        t = self._check(ticker)
        return [{"date": d, "headline": h, "label": lbl} for d, h, lbl in SAMPLE_NEWS.get(t, [])]


class YFinanceMarket:  # pragma: no cover - requires network + optional dependency
    """Real market data via yfinance (``pip install yfinance``)."""

    def __init__(self, universe: list[str]) -> None:
        import yfinance  # noqa: F401

        self.universe = universe

    def tickers(self) -> list[str]:
        return self.universe

    def history(self, ticker: str, days: int = 260) -> np.ndarray:
        import yfinance as yf

        h = yf.Ticker(ticker).history(period=f"{int(days * 1.5)}d")["Close"].to_numpy()
        return h[-days:]

    def fundamentals(self, ticker: str) -> Fundamentals:
        import yfinance as yf

        i = yf.Ticker(ticker).info
        return Fundamentals(ticker, i.get("shortName", ticker), i.get("sector", "?"), i.get("trailingPE") or 0.0,
                            i.get("revenueGrowth") or 0.0, i.get("profitMargins") or 0.0, i.get("dividendYield") or 0.0,
                            (i.get("debtToEquity") or 0.0) / 100, (i.get("marketCap") or 0) / 1e9)

    def news(self, ticker: str) -> list[dict[str, str]]:
        import yfinance as yf

        return [{"date": "", "headline": n.get("title", ""), "label": ""} for n in yf.Ticker(ticker).news[:5]]


def market_from_env() -> "Market":
    """MARKET_BACKEND = sample (default) | yfinance | alphavantage; MARKET_UNIVERSE = comma-separated tickers."""
    import os

    backend = os.getenv("MARKET_BACKEND", "sample").lower()
    universe = [t.strip() for t in os.getenv("MARKET_UNIVERSE", "AAPL,MSFT,NVDA,JNJ,XOM,KO").split(",") if t.strip()]
    if backend == "yfinance":
        return YFinanceMarket(universe)
    if backend == "alphavantage":
        from agentkit.integrations.market_data import AlphaVantageMarket

        return AlphaVantageMarket(universe)
    return SampleMarket()


# ----------------------------------------------------------------- analytics
def rsi(prices: np.ndarray, period: int = 14) -> float:
    d = np.diff(prices[-(period + 1):])
    gain, loss = d[d > 0].sum() / period, -d[d < 0].sum() / period
    if loss == 0:
        return 100.0
    return round(100 - 100 / (1 + gain / loss), 1)


def metrics(prices: np.ndarray) -> dict[str, float]:
    rets = np.diff(np.log(prices))
    peak = np.maximum.accumulate(prices)
    vol = float(rets.std() * math.sqrt(252))
    ann = float(rets.mean() * 252)
    return {
        "price": float(prices[-1]),
        "return_1m": round(float(prices[-1] / prices[-22] - 1), 4),
        "return_6m": round(float(prices[-1] / prices[-126] - 1), 4),
        "return_1y": round(float(prices[-1] / prices[-252] - 1), 4) if len(prices) >= 252 else float("nan"),
        "volatility": round(vol, 4),
        "sharpe": round(ann / vol, 2) if vol else 0.0,
        "max_drawdown": round(float((prices / peak - 1).min()), 4),
        "sma50": round(float(prices[-50:].mean()), 2),
        "sma200": round(float(prices[-200:].mean()), 2),
        "rsi14": rsi(prices),
    }


def snapshot(market: Market, ticker: str) -> dict[str, Any]:
    f = market.fundamentals(ticker)
    m = metrics(market.history(ticker))
    return {**f.__dict__, **m, "trend": "uptrend" if m["sma50"] > m["sma200"] else "downtrend"}
