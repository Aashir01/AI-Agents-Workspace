import json

import pytest

from agentkit import AutoApprover, MockLLM
from agentkit.hitl import ApprovalQueue, QueueApprover
from fin_research.agents import StockPickerCrew, Trader, mock_policy, news_digest
from fin_research.market import SampleMarket, metrics, rsi
from fin_research.portfolio import Accounts, AlertEngine, RiskLimits, RiskViolation
from fin_research.screener import ScreenCriteria, screen


@pytest.fixture
def market():
    return SampleMarket()


def test_metrics_and_determinism(market):
    assert (SampleMarket().history("NOVA") == market.history("NOVA")).all()
    m = metrics(market.history("GRID"))
    assert set(m) >= {"sharpe", "max_drawdown", "rsi14", "sma200"} and m["max_drawdown"] <= 0
    assert 0 <= rsi(market.history("NOVA")) <= 100


def test_screener_filters(market):
    rows = screen(market, ScreenCriteria(min_dividend_yield=0.02))
    assert rows and all(r["dividend_yield"] >= 0.02 for r in rows)
    assert "PNNY" not in {r["ticker"] for r in screen(market)}  # penny stock excluded
    assert all(r["sector"] == "Technology" for r in screen(market, ScreenCriteria(sectors=["Technology"])))


def test_risk_limits(market):
    acc = Accounts(market, limits=RiskLimits(max_position_pct=0.2))
    acc.open("t")
    with pytest.raises(RiskViolation, match="below"):
        acc.trade("t", "PNNY", "buy", 100, "cheap lottery ticket for fun")
    with pytest.raises(RiskViolation, match="rationale"):
        acc.trade("t", "GRID", "buy", 10, "yolo")
    with pytest.raises(RiskViolation, match="no shorting"):
        acc.trade("t", "GRID", "sell", 10, "sell what I do not own at all")
    with pytest.raises(RiskViolation, match="exceed"):
        acc.trade("t", "GRID", "buy", 300, "large position in a utility name")
    ok = acc.trade("t", "GRID", "buy", 100, "Utility with 4.1% dividend yield")
    assert ok["qty"] == 100 and acc.report("t")["positions"][0]["ticker"] == "GRID"


def test_news_digest(market):
    assert news_digest(market, "QBIT", MockLLM(mock_policy)).sentiment == "negative"
    assert news_digest(market, "GRID", MockLLM(mock_policy)).sentiment == "neutral"


def test_stock_picker_crew_with_memory(market, tmp_path):
    mem = tmp_path / "picks.json"
    crew = StockPickerCrew(market, MockLLM(mock_policy), memory_path=mem)
    first = crew.run()
    assert first.ticker and first.rejected
    second = crew.run()
    assert second.ticker != first.ticker  # memory prevents repeating the last pick
    assert len(json.loads(mem.read_text())) == 2


def test_traders_follow_strategies(market):
    acc = Accounts(market)
    for name in ("warren", "cathie", "ray"):
        out = Trader(name, acc, market, MockLLM(mock_policy)).run_session()
        assert "not investment advice" in out
    w = {p["ticker"] for p in acc.report("warren")["positions"]}
    c = {p["ticker"] for p in acc.report("cathie")["positions"]}
    assert w and c and w != c
    assert all(t["rationale"] for t in acc.trades("cathie"))


def test_large_trades_need_human_approval(market):
    q = ApprovalQueue()
    acc = Accounts(market, limits=RiskLimits(approval_over=1000))
    out = Trader("warren", acc, market, MockLLM(mock_policy), approver=QueueApprover(q)).run_session()
    assert "Not executed" in out and len(q.list()) == 3 and not acc.trades("warren")


def test_alerts(market):
    acc = Accounts(market)
    acc.open("a")
    acc.trade("a", "NOVA", "buy", 300, "Growth name with positive contract news")
    market.set_price("NOVA", acc.price("NOVA") * 0.8)
    got = []
    engine = AlertEngine(market, acc, notify=got.append)
    alerts = engine.scan("a", ["QBIT"])
    kinds = {(a.ticker, a.kind) for a in alerts}
    assert ("NOVA", "price_move") in kinds and ("NOVA", "drawdown") in kinds and ("QBIT", "news") in kinds
    assert got == alerts
    assert engine.scan("a", ["QBIT"]) == []  # already-sent alerts are not repeated
