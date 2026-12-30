"""Financial research agents.

* ``news_digest``      - per-ticker news summary + sentiment (structured output).
* ``StockPickerCrew``  - trend scout -> analyst -> picker crew with memory of past picks.
* ``Trader``           - autonomous paper traders with distinct strategies, working through the
                         market/accounts MCP servers, under hard risk limits + human approval for large trades.

Everything here is research tooling, not investment advice.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentkit import Agent, BannedPhraseGuard, GuardrailPipeline, PolicyApprover, Tracer, get_llm
from agentkit.crew import Crew, Task
from agentkit.llm import MockRequest, ToolCall, call, call_many, say
from agentkit.mcp_bridge import tools_from_server

from .market import Market
from .mcp_market import create_accounts_server, create_market_server
from .portfolio import Accounts

DISCLAIMER = "\n\n_This is AI-generated research for informational purposes, not investment advice._"
class PromiseGuard(BannedPhraseGuard):
    """Blocks promises of returns however they are phrased ("guaranteed 40% return", "no risk")."""

    PATTERN = re.compile(r"\bguarantee[ds]?\b(?:\W+\w+){0,4}?\W+(?:return|profit|gain|upside)s?\b|\bno[- ]risk\b|"
                         r"\bzero[- ]risk\b|\bcan(?:no|')t (?:lose|go wrong)\b", re.I)

    def check(self, text, context=None):
        res = super().check(text, context)
        if res.passed and (m := self.PATTERN.search(text)):
            from agentkit.guardrails import GuardResult

            return GuardResult(self.name, False, self.action, f"promise of returns: '{m.group(0)}'")
        return res


COMPLIANCE = GuardrailPipeline(output_guards=[PromiseGuard(
    ["guaranteed return", "guaranteed profit", "risk-free", "can't lose", "cannot lose", "sure thing"])])


# ------------------------------------------------------------------ models
class NewsDigest(BaseModel):
    ticker: str
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    summary: str
    key_points: list[str]


class StockPick(BaseModel):
    ticker: str
    company: str
    conviction: Literal["low", "medium", "high"]
    thesis: str
    catalysts: list[str]
    risks: list[str]
    rejected: list[str] = Field(description="Other candidates and why they were not picked")


def news_digest(market: Market, ticker: str, llm: Any | None = None) -> NewsDigest:
    llm = llm or get_llm(mock_policy)
    items = market.news(ticker)
    return llm.structured(
        system="Summarise company news for a portfolio manager. Be factual; classify overall sentiment.",
        messages=[{"role": "user", "content": f"Ticker: {ticker}\n<news>\n{json.dumps(items)}\n</news>"}],
        schema=NewsDigest, effort="low")


# ----------------------------------------------------------- picker crew
class StockPickerCrew:
    def __init__(self, market: Market, llm: Any | None = None, memory_path: str | Path | None = None,
                 tracer: Tracer | None = None) -> None:
        self.market = market
        self.llm = llm or get_llm(mock_policy)
        self.memory_path = Path(memory_path) if memory_path else None
        self.tracer = tracer or Tracer(project="fin_research")
        self.tools = tools_from_server(create_market_server(market))

    def memory(self) -> list[dict[str, Any]]:
        if self.memory_path and self.memory_path.exists():
            return json.loads(self.memory_path.read_text())
        return []

    def run(self, sector: str = "") -> StockPick:
        past = [m["ticker"] for m in self.memory()[-3:]]
        scout = Agent("trend-scout", SCOUT_PROMPT, self.llm, self.tools, tracer=self.tracer)
        analyst = Agent("financial-analyst", ANALYST_PROMPT, self.llm, self.tools, tracer=self.tracer)
        picker = Agent("stock-picker", PICKER_PROMPT, self.llm, tracer=self.tracer)
        crew = Crew([
            Task("find_trending", "Find 3-4 promising candidates{sector_hint}. Avoid recently picked: {past}.", scout,
                 expected_output="Candidate tickers with one-line reasons"),
            Task("research", "Research each candidate in depth (snapshot + news).", analyst,
                 depends_on=["find_trending"], expected_output="Per-ticker analysis with numbers"),
            Task("pick", "Pick the single best candidate and explain why the others were rejected.", picker,
                 depends_on=["research"], output_schema=StockPick),
        ])
        out = crew.kickoff(sector_hint=f" in the {sector} sector" if sector else "", past=past or "none")
        pick: StockPick = out["pick"].structured  # type: ignore[assignment]
        if self.memory_path:
            mem = self.memory() + [pick.model_dump()]
            self.memory_path.write_text(json.dumps(mem, indent=2))
        return pick


SCOUT_PROMPT = """You are a trend scout at an investment research firm. Use screen_stocks (try a couple of
filter sets) and get_news to shortlist candidates with improving fundamentals or momentum. Exclude penny stocks."""
ANALYST_PROMPT = """You are a senior financial analyst. For each candidate call get_snapshot and get_news (in
parallel). Compare valuation, growth, margins, momentum, volatility and drawdown. Quote the numbers."""
PICKER_PROMPT = """You are a portfolio manager. Choose the single best risk-adjusted idea from the research.
Be balanced: name concrete catalysts and risks. Never promise returns."""


# ---------------------------------------------------------------- traders
STRATEGIES = {
    "warren": "Value investor: buy quality companies (high margins, sensible debt) at low P/E; hold long term; "
              "sell only when the thesis breaks.",
    "cathie": "Growth/momentum investor: buy fast-growing companies in uptrends with positive news; cut losers "
              "quickly (sell positions down more than 10%).",
    "ray": "Income & diversification: favour dividend payers across different sectors; keep any single position "
           "small and rebalance concentration.",
}


class Trader:
    def __init__(self, name: str, accounts: Accounts, market: Market, llm: Any | None = None,
                 approver: Any | None = None, tracer: Tracer | None = None) -> None:
        if name not in STRATEGIES:
            raise ValueError(f"unknown trader {name}; options {list(STRATEGIES)}")
        self.name = name
        self.accounts = accounts
        accounts.open(name, strategy=STRATEGIES[name])
        tools = (tools_from_server(create_market_server(market))
                 + tools_from_server(create_accounts_server(accounts), approval_for={"buy", "sell"}))
        limit = accounts.limits.approval_over

        def small_enough(c: ToolCall) -> bool:
            # Trades below the threshold auto-approve; larger ones need a human.
            return accounts.price(c.input["ticker"]) * int(c.input["quantity"]) <= limit

        self.agent = Agent(f"trader-{name}", TRADER_PROMPT.format(name=name, strategy=STRATEGIES[name]),
                           llm or get_llm(mock_policy), tools, approver=approver or PolicyApprover(small_enough),
                           guardrails=COMPLIANCE, tracer=tracer, max_turns=12)

    def run_session(self) -> str:
        res = self.agent.run(f"Account: {self.name}. Review your portfolio and the market, then make the trades "
                             "your strategy calls for (or none). Finish with a short summary of what you did and why.")
        return res.text + DISCLAIMER


TRADER_PROMPT = """You are {name}, an autonomous portfolio manager running a paper-trading account named '{name}'.
Strategy: {strategy}
Process: (1) get_portfolio and risk_limits, (2) screen_stocks / get_snapshot / get_news to find ideas,
(3) place at most 3 trades with buy/sell, each with a specific rationale citing numbers.
Respect the risk limits (they are also enforced server-side). Never describe returns as guaranteed."""


# ============================================================ offline policy
def mock_policy(req: MockRequest):
    text = req.last_user_text
    if req.schema is NewsDigest:
        t = re.search(r"Ticker: (\S+)", text).group(1)
        items = json.loads(re.search(r"<news>\n(.*)\n</news>", text, re.S).group(1))
        labels = {i["label"] for i in items}
        sent = "neutral" if not items else (labels.pop() if len(labels) == 1 else "mixed")
        return NewsDigest(ticker=t, sentiment=sent, key_points=[i["headline"] for i in items],
                          summary=(f"{len(items)} recent headlines; overall {sent}." if items else "No recent news."))
    if req.schema is StockPick:
        data = json.loads(re.search(r"<data>(.*?)</data>", text, re.S).group(1))
        ranked = sorted(data, key=lambda d: (d["negative_news"], -d["score"]))
        best = ranked[0]
        return StockPick(ticker=best["ticker"], company=best["name"],
                         conviction="high" if best["score"] > 60 else "medium",
                         thesis=(f"{best['name']} combines {best['revenue_growth']:.0%} revenue growth with a "
                                 f"{best['profit_margin']:.0%} margin at {best['pe']}x earnings, in an {best['trend']}."),
                         catalysts=best["headlines"] or ["Continued execution on growth"],
                         risks=[f"Volatility of {best['volatility']:.0%} annualised", "Valuation could compress"],
                         rejected=[f"{d['ticker']}: " + ("negative news flow" if d["negative_news"] else "lower composite score")
                                   for d in ranked[1:]])
    who = req.system or ""
    if "trend scout" in who:
        if not req.called("screen_stocks"):
            return call("screen_stocks", top=4)
        rows = json.loads(req.results_for("screen_stocks")[-1])
        past = re.search(r"Avoid recently picked: (.+?)\.", req.first_user_text).group(1)
        rows = [r for r in rows if r["ticker"] not in past][:3]
        return say("Candidates: " + ", ".join(f"{r['ticker']} (score {r['score']})" for r in rows))
    if "senior financial analyst" in who:
        tickers = re.findall(r"\b([A-Z]{3,5}\d?)\b \(score", req.first_user_text)
        if not req.called("get_snapshot"):
            return call_many(*[("get_snapshot", {"ticker": t}) for t in tickers], *[("get_news", {"ticker": t}) for t in tickers])
        snaps = [json.loads(s) for s in req.results_for("get_snapshot")]
        news = [json.loads(n) for n in req.results_for("get_news")]
        rows = []
        from .screener import score

        for s, n in zip(snaps, news):
            rows.append({"ticker": s["ticker"], "name": s["name"], "score": score(s), "pe": s["pe"],
                         "revenue_growth": s["revenue_growth"], "profit_margin": s["profit_margin"], "trend": s["trend"],
                         "volatility": s["volatility"], "negative_news": any(x["label"] == "negative" for x in n),
                         "headlines": [x["headline"] for x in n]})
        return say("Analysis:\n<data>" + json.dumps(rows) + "</data>")
    if "autonomous portfolio manager" in who:
        name = re.search(r"Account: (\w+)", req.first_user_text).group(1)
        if not req.called("get_portfolio"):
            return call_many(("get_portfolio", {"account": name}), ("risk_limits", {}), ("screen_stocks", {"top": 12}))
        if req.called("buy") or req.called("sell"):
            done = [r for n, r in req.tool_results() if n in ("buy", "sell")]
            lines = []
            for r in done:
                if r.startswith(("Error", "Not executed")):
                    lines.append(f"- {r.splitlines()[0][:160]}")
                else:
                    t = json.loads(r)
                    lines.append(f"- {t['side']} {t['qty']} {t['ticker']} @ ${t['price']:.2f}")
            return say(f"{name} session complete. Trades:\n" + "\n".join(lines))
        port = json.loads(req.results_for("get_portfolio")[-1])
        limits = json.loads(req.results_for("risk_limits")[-1])
        rows = json.loads(req.results_for("screen_stocks")[-1])
        held = {p["ticker"]: p for p in port["positions"]}
        calls: list[tuple[str, dict[str, Any]]] = []
        for p in port["positions"]:
            if name == "cathie" and p["pnl_pct"] < -0.10:
                calls.append(("sell", {"account": name, "ticker": p["ticker"], "quantity": p["qty"],
                                       "rationale": f"Stop-loss: position down {p['pnl_pct']:.1%} from cost"}))
        if name == "warren":
            picks = sorted([r for r in rows if r["profit_margin"] > 0.12 and 0 < r["pe"] < 25], key=lambda r: r["pe"])
            why = lambda r: f"Quality at a fair price: P/E {r['pe']}, margin {r['profit_margin']:.0%}"
        elif name == "cathie":
            picks = sorted([r for r in rows if r["trend"] == "uptrend" and r["revenue_growth"] > 0.15 and r["rsi14"] > 30],
                           key=lambda r: -r["revenue_growth"])
            why = lambda r: f"Growth {r['revenue_growth']:.0%} with price in an uptrend (6m {r['return_6m']:+.0%})"
        else:
            picks = sorted([r for r in rows if r["dividend_yield"] >= 0.02], key=lambda r: -r["dividend_yield"])
            seen: set[str] = set()
            picks = [r for r in picks if not (r["sector"] in seen or seen.add(r["sector"]))]
            why = lambda r: f"Dividend yield {r['dividend_yield']:.1%} adds {r['sector']} diversification"
        budget = min(limits["max_trade_value"], port["equity"] * min(0.10, limits["max_position_pct"] * 0.8))
        for r in [r for r in picks if r["ticker"] not in held][:3 - len(calls)]:
            qty = math.floor(budget / r["price"])
            if qty > 0:
                calls.append(("buy", {"account": name, "ticker": r["ticker"], "quantity": qty, "rationale": why(r)}))
        if not calls:
            return say(f"{name}: no trades today - nothing meets the strategy's criteria.")
        return call_many(*calls)
    return say("Done.")
