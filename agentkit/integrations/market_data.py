"""Alpha Vantage market data (prices, fundamentals, news with sentiment).

Implements the same ``Market`` interface as the sample market in fin_research.
Free keys allow ~25 requests/day, so responses are cached per process.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import httpx
import numpy as np

from ._http import IntegrationError, check, client


class AlphaVantageMarket:
    URL = "https://www.alphavantage.co/query"

    def __init__(self, universe: list[str], api_key: str | None = None, http: httpx.Client | None = None) -> None:
        self.universe = [t.upper() for t in universe]
        self.key = api_key or os.environ["ALPHAVANTAGE_API_KEY"]
        self.http = client(http)
        self._get = lru_cache(maxsize=256)(self._fetch)

    def _fetch(self, function: str, symbol: str = "", extra: tuple = ()) -> dict[str, Any]:
        params = {"function": function, "apikey": self.key, **dict(extra)}
        if symbol:
            params["symbol" if function != "NEWS_SENTIMENT" else "tickers"] = symbol
        data = check(self.http.get(self.URL, params=params), f"Alpha Vantage {function}").json()
        if "Note" in data or "Information" in data or "Error Message" in data:
            raise IntegrationError(data.get("Error Message") or data.get("Note") or data.get("Information"))
        return data

    def tickers(self) -> list[str]:
        return self.universe

    def history(self, ticker: str, days: int = 260) -> np.ndarray:
        size = "full" if days > 100 else "compact"
        d = self._get("TIME_SERIES_DAILY", ticker.upper(), (("outputsize", size),))
        series = d["Time Series (Daily)"]
        closes = [float(series[k]["4. close"]) for k in sorted(series)]
        return np.array(closes[-days:])

    def fundamentals(self, ticker: str):
        from fin_research.market import Fundamentals

        o = self._get("OVERVIEW", ticker.upper())
        f = lambda k: float(o.get(k) or 0) if (o.get(k) or "None") not in ("None", "-") else 0.0  # noqa: E731
        return Fundamentals(ticker.upper(), o.get("Name", ticker), o.get("Sector", "?").title(), f("PERatio"),
                            f("QuarterlyRevenueGrowthYOY"), f("ProfitMargin"), f("DividendYield"),
                            0.0, f("MarketCapitalization") / 1e9)

    def news(self, ticker: str) -> list[dict[str, str]]:
        d = self._get("NEWS_SENTIMENT", ticker.upper(), (("limit", "20"),))
        out = []
        for item in d.get("feed", [])[:8]:
            label = item.get("overall_sentiment_label", "").lower()
            label = "positive" if "bullish" in label else "negative" if "bearish" in label else "neutral"
            t = item.get("time_published", "")
            out.append({"date": f"{t[:4]}-{t[4:6]}-{t[6:8]}" if len(t) >= 8 else "",
                        "headline": item.get("title", ""), "label": label, "url": item.get("url", "")})
        return out
