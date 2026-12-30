"""Financial research assistant CLI (sample market = fictional tickers; not investment advice).

    python -m fin_research screen --sector Technology --uptrend
    python -m fin_research news NOVA QBIT
    python -m fin_research pick [--sector Healthcare]
    python -m fin_research trade --traders warren cathie ray
    python -m fin_research alerts --account warren
"""
from __future__ import annotations

import argparse

from agentkit import claude_available

from .agents import DISCLAIMER, StockPickerCrew, Trader, news_digest
from .market import market_from_env
from .portfolio import Accounts, AlertEngine, notifier_adapter
from .screener import ScreenCriteria, screen


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--sector", action="append", default=[])
    s.add_argument("--max-pe", type=float)
    s.add_argument("--min-growth", type=float)
    s.add_argument("--min-yield", type=float)
    s.add_argument("--uptrend", action="store_true")
    n = sub.add_parser("news")
    n.add_argument("tickers", nargs="+")
    p = sub.add_parser("pick")
    p.add_argument("--sector", default="")
    p.add_argument("--memory", default="output/picks.json")
    t = sub.add_parser("trade")
    t.add_argument("--traders", nargs="+", default=["warren", "cathie", "ray"])
    t.add_argument("--db", default="output/accounts.sqlite3")
    al = sub.add_parser("alerts")
    al.add_argument("--account", default="warren")
    al.add_argument("--db", default="output/accounts.sqlite3")
    al.add_argument("--watch", nargs="*", default=[])
    a = ap.parse_args()

    market = market_from_env()
    kind = type(market).__name__.replace("Market", "").lower() or "sample"
    label = "sample market of fictional companies" if kind == "sample" else f"live data via {kind}"
    print(f"[{'Claude' if claude_available() else 'offline mock'} mode · {label}]\n")
    if a.cmd == "screen":
        rows = screen(market, ScreenCriteria(sectors=a.sector, max_pe=a.max_pe, min_revenue_growth=a.min_growth,
                                             min_dividend_yield=a.min_yield, uptrend_only=a.uptrend))
        print(f"{'TICKER':7}{'SECTOR':12}{'PRICE':>9}{'P/E':>7}{'GROWTH':>8}{'6M':>8}{'VOL':>7}{'RSI':>6}{'SCORE':>7}")
        for r in rows:
            print(f"{r['ticker']:7}{r['sector'][:11]:12}{r['price']:>9.2f}{r['pe']:>7.1f}{r['revenue_growth']:>8.0%}"
                  f"{r['return_6m']:>8.0%}{r['volatility']:>7.0%}{r['rsi14']:>6.0f}{r['score']:>7.1f}")
    elif a.cmd == "news":
        for tk in a.tickers:
            d = news_digest(market, tk)
            print(f"{d.ticker}: {d.sentiment.upper()} - {d.summary}", *[f"  - {k}" for k in d.key_points], sep="\n")
    elif a.cmd == "pick":
        from pathlib import Path

        Path(a.memory).parent.mkdir(parents=True, exist_ok=True)
        pk = StockPickerCrew(market, memory_path=a.memory).run(a.sector)
        print(f"PICK: {pk.ticker} ({pk.company}) - conviction {pk.conviction}\n{pk.thesis}")
        print("Catalysts:", *pk.catalysts, sep="\n  + ")
        print("Risks:", *pk.risks, sep="\n  - ")
        print("Rejected:", *pk.rejected, sep="\n  x ")
        print(DISCLAIMER)
    elif a.cmd == "trade":
        from pathlib import Path

        Path(a.db).parent.mkdir(parents=True, exist_ok=True)
        acc = Accounts(market, a.db)
        for name in a.traders:
            print(Trader(name, acc, market).run_session(), "\n")
            r = acc.report(name)
            print(f"  equity ${r['equity']:,.2f} | cash ${r['cash']:,.2f} | positions "
                  + ", ".join(f"{p['ticker']} {p['weight']:.0%}" for p in r["positions"]) + "\n")
    elif a.cmd == "alerts":
        from pathlib import Path

        Path(a.db).parent.mkdir(parents=True, exist_ok=True)
        acc = Accounts(market, a.db)
        if a.account not in acc.accounts():
            acc.open(a.account)
        from agentkit.integrations import notifier_from_env

        alerts = AlertEngine(market, acc, notify=notifier_adapter(notifier_from_env())).scan(a.account, a.watch)
        print(f"{len(alerts)} alert(s) for {a.account}")


if __name__ == "__main__":
    main()
