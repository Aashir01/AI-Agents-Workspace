"""Paper-trading accounts with hard risk limits, plus a portfolio alert engine."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .market import Market, metrics


class RiskViolation(ValueError):
    pass


@dataclass
class RiskLimits:
    max_position_pct: float = 0.25      # of total equity per ticker
    max_trade_value: float = 25_000.0
    min_cash_pct: float = 0.05
    max_trades_per_day: int = 10
    min_price: float = 5.0              # no penny stocks
    approval_over: float = 10_000.0     # human approval above this trade value


class Accounts:
    """SQLite-backed paper-trading ledger. Long-only, no leverage, every trade justified and logged."""

    def __init__(self, market: Market, path: str | Path = ":memory:", limits: RiskLimits | None = None) -> None:
        self.market = market
        self.limits = limits or RiskLimits()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (name TEXT PRIMARY KEY, cash REAL, strategy TEXT);
            CREATE TABLE IF NOT EXISTS holdings (name TEXT, ticker TEXT, qty INTEGER, cost REAL, PRIMARY KEY(name, ticker));
            CREATE TABLE IF NOT EXISTS trades (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, name TEXT, ticker TEXT,
                side TEXT, qty INTEGER, price REAL, rationale TEXT);""")

    def accounts(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT name FROM accounts ORDER BY name")]

    def open(self, name: str, cash: float = 100_000.0, strategy: str = "") -> None:
        self.db.execute("INSERT OR IGNORE INTO accounts VALUES (?,?,?)", (name, cash, strategy))
        self.db.commit()

    def price(self, ticker: str) -> float:
        return float(self.market.history(ticker, 2)[-1])

    def holdings(self, name: str) -> dict[str, dict[str, float]]:
        return {t: {"qty": q, "avg_cost": c} for t, q, c in
                self.db.execute("SELECT ticker, qty, cost FROM holdings WHERE name=? AND qty>0", (name,))}

    def cash(self, name: str) -> float:
        r = self.db.execute("SELECT cash FROM accounts WHERE name=?", (name,)).fetchone()
        if not r:
            raise ValueError(f"no account {name}")
        return float(r[0])

    def equity(self, name: str) -> float:
        return self.cash(name) + sum(h["qty"] * self.price(t) for t, h in self.holdings(name).items())

    def report(self, name: str) -> dict[str, Any]:
        eq = self.equity(name)
        pos = []
        for t, h in self.holdings(name).items():
            p = self.price(t)
            pos.append({"ticker": t, "qty": h["qty"], "avg_cost": round(h["avg_cost"], 2), "price": p,
                        "value": round(h["qty"] * p, 2), "weight": round(h["qty"] * p / eq, 4),
                        "pnl_pct": round(p / h["avg_cost"] - 1, 4)})
        return {"account": name, "cash": round(self.cash(name), 2), "equity": round(eq, 2), "positions": pos}

    def check(self, name: str, ticker: str, side: str, qty: int) -> float:
        """Raise RiskViolation if the trade breaks a limit; return its value."""
        L = self.limits
        if qty <= 0:
            raise RiskViolation("quantity must be positive")
        price = self.price(ticker)
        value = price * qty
        if side == "buy":
            if price < L.min_price:
                raise RiskViolation(f"{ticker} at ${price:.2f} is below the ${L.min_price} minimum price")
            if value > L.max_trade_value:
                raise RiskViolation(f"trade value ${value:,.0f} exceeds ${L.max_trade_value:,.0f} limit")
            eq = self.equity(name)
            if self.cash(name) - value < L.min_cash_pct * eq:
                raise RiskViolation("insufficient cash (must keep a cash buffer)")
            held = self.holdings(name).get(ticker, {"qty": 0})["qty"]
            if (held + qty) * price > L.max_position_pct * eq:
                raise RiskViolation(f"position would exceed {L.max_position_pct:.0%} of equity")
        elif side == "sell":
            held = self.holdings(name).get(ticker, {"qty": 0})["qty"]
            if qty > held:
                raise RiskViolation(f"cannot sell {qty} {ticker}; holding {held} (no shorting)")
        else:
            raise RiskViolation("side must be buy or sell")
        n = self.db.execute("SELECT COUNT(*) FROM trades WHERE name=? AND ts>?", (name, time.time() - 86400)).fetchone()[0]
        if n >= L.max_trades_per_day:
            raise RiskViolation("daily trade limit reached")
        return value

    def trade(self, name: str, ticker: str, side: str, qty: int, rationale: str) -> dict[str, Any]:
        ticker = ticker.upper()
        if len(rationale.strip()) < 15:
            raise RiskViolation("every trade needs a written rationale")
        self.check(name, ticker, side, qty)
        price = self.price(ticker)
        sign = 1 if side == "buy" else -1
        h = self.holdings(name).get(ticker, {"qty": 0, "avg_cost": 0.0})
        new_qty = h["qty"] + sign * qty
        avg = ((h["qty"] * h["avg_cost"] + qty * price) / new_qty) if side == "buy" else h["avg_cost"]
        self.db.execute("INSERT OR REPLACE INTO holdings VALUES (?,?,?,?)", (name, ticker, new_qty, avg))
        self.db.execute("UPDATE accounts SET cash=cash-? WHERE name=?", (sign * qty * price, name))
        self.db.execute("INSERT INTO trades(ts,name,ticker,side,qty,price,rationale) VALUES (?,?,?,?,?,?,?)",
                        (time.time(), name, ticker, side, qty, price, rationale))
        self.db.commit()
        return {"account": name, "ticker": ticker, "side": side, "qty": qty, "price": price,
                "cash_after": round(self.cash(name), 2)}

    def trades(self, name: str) -> list[dict[str, Any]]:
        cols = ["id", "ts", "name", "ticker", "side", "qty", "price", "rationale"]
        return [dict(zip(cols, r)) for r in self.db.execute("SELECT * FROM trades WHERE name=? ORDER BY id", (name,))]


# ------------------------------------------------------------------- alerts
@dataclass
class Alert:
    ticker: str
    kind: str
    severity: str
    message: str


@dataclass
class AlertRules:
    move_pct: float = 0.05           # daily move
    drawdown_from_cost: float = 0.10
    concentration: float = 0.30
    rsi_high: float = 75
    rsi_low: float = 25
    negative_news: bool = True


class AlertEngine:
    def __init__(self, market: Market, accounts: Accounts, rules: AlertRules | None = None,
                 notify: Callable[[Alert], None] | None = None) -> None:
        self.market, self.accounts = market, accounts
        self.rules = rules or AlertRules()
        self.notify = notify or (lambda a: print(f"[{a.severity.upper()}] {a.ticker} {a.kind}: {a.message}"))
        self.sent: set[tuple[str, str]] = set()

    def scan(self, account: str, watchlist: list[str] | None = None) -> list[Alert]:
        R = self.rules
        rep = self.accounts.report(account)
        alerts: list[Alert] = []
        tickers = {p["ticker"] for p in rep["positions"]} | set(watchlist or [])
        for t in sorted(tickers):
            px = self.market.history(t, 260)
            m = metrics(px)
            day = px[-1] / px[-2] - 1
            if abs(day) >= R.move_pct:
                alerts.append(Alert(t, "price_move", "high" if abs(day) >= 2 * R.move_pct else "medium",
                                    f"moved {day:+.1%} today to ${px[-1]:.2f}"))
            if m["rsi14"] >= R.rsi_high:
                alerts.append(Alert(t, "overbought", "low", f"RSI {m['rsi14']}"))
            elif m["rsi14"] <= R.rsi_low:
                alerts.append(Alert(t, "oversold", "low", f"RSI {m['rsi14']}"))
            if R.negative_news:
                for n in self.market.news(t):
                    if n.get("label") == "negative":
                        alerts.append(Alert(t, "news", "medium", n["headline"]))
        for p in rep["positions"]:
            if p["pnl_pct"] <= -R.drawdown_from_cost:
                alerts.append(Alert(p["ticker"], "drawdown", "high", f"{p['pnl_pct']:.1%} below average cost"))
            if p["weight"] >= R.concentration:
                alerts.append(Alert(p["ticker"], "concentration", "medium", f"{p['weight']:.0%} of portfolio"))
        fresh = [a for a in alerts if (a.ticker, a.kind + a.message) not in self.sent]
        for a in fresh:
            self.sent.add((a.ticker, a.kind + a.message))
            self.notify(a)
        return fresh


def notifier_adapter(notifier) -> Callable[[Alert], None]:
    """Send alerts through an ``agentkit.integrations`` notifier (Slack, webhook, console)."""
    icons = {"high": "!!", "medium": "!", "low": "i"}

    def send(a: Alert) -> None:
        notifier.notify(f"[{icons.get(a.severity, '')}] {a.ticker} {a.kind.replace('_', ' ')}", a.message,
                        fields={"severity": a.severity, "ticker": a.ticker})

    return send


def webhook_notifier(url: str) -> Callable[[Alert], None]:  # pragma: no cover - network
    import urllib.request

    def send(a: Alert) -> None:
        req = urllib.request.Request(url, data=json.dumps(a.__dict__).encode(), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)

    return send
