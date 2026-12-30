"""Eval suites for the eight projects.

Each suite returns ``(target, cases)``. The same suites run offline against the scripted
mock backend (CI: checks plumbing, guardrails, routing and the deterministic rules) and
live against Claude (``ANTHROPIC_API_KEY`` set: checks real answer quality, with an LLM
judge for rubric cases).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable

from agentkit.evals import (Case, contains, load_jsonl, not_contains, predicate, regex, status_is, used_tool)

DATA = Path(__file__).parent / "data"
Suite = Callable[[], tuple[Callable[[Case], Any], list[Case]]]


# ------------------------------------------------------------------ 01 support
def support() -> tuple[Callable[[Case], Any], list[Case]]:
    from support_agent.agent import SupportAgent

    def target(case: Case):
        bot = SupportAgent(case.meta.get("industry", "clinic"))
        turns = case.input if isinstance(case.input, list) else [case.input]
        reply, tools, sid = None, [], None
        for t in turns:
            reply = bot.chat(t, sid)
            sid = reply.session_id
            tools += reply.tools
        reply.tools = tools  # judge tool use across the whole conversation
        return reply

    return target, load_jsonl(DATA / "support.jsonl")


# ------------------------------------------------------------------ 02 AI SDR
def sdr() -> tuple[Callable[[Case], Any], list[Case]]:
    from ai_sdr.models import EmailDraft, ResearchBrief
    from ai_sdr.pipeline import SDRPipeline, compliance_issues

    brief = ResearchBrief(company="Harbor Dental Group", summary="Dental group with 6 clinics",
                          pains=["phones ring out after 5pm"], triggers=["opened a sixth clinic in October"],
                          personalization_hooks=["opened a sixth clinic in Portland in October"], sources=["news"])
    raw = {"company": {"name": "Harbor Dental Group", "contact": {"email": "lee@harbordental.com"}}, "news": []}

    def draft(body: str, subject: str = "Quick question about your new Portland clinic") -> EmailDraft:
        return EmailDraft(style="concise", subject=subject, body=body)

    good = ("Hi Lee, congrats on opening your sixth clinic in Portland in October. When phones ring out after "
            "5pm, patients book elsewhere. Our AI front desk answers every call and books straight into your "
            "calendar. Worth a 15-minute look next week?")

    def target(case: Case):
        kind = case.meta["kind"]
        if kind == "compliance":
            return {"issues": compliance_issues(case.input, brief, raw, "15-minute AI front desk")}
        p = SDRPipeline()
        if kind == "opt_out":
            p.crm["upsert_lead"].run({"company": "x", "domain": "x", "name": "x", "title": "x",
                                      "email": case.input, "industry": "x", "size": 1, "country": "US", "score": 1})
            p.crm["set_do_not_contact"].run({"email": case.input, "reason": "asked to stop"})
        results = p.run(limit=case.meta.get("limit", 5))
        return {"results": [{"company": r.company, "email": r.email, "status": r.status, "issues": r.issues,
                             "body": r.chosen.body if r.chosen else ""} for r in results],
                "sent": p.outbox.sent()}

    def no_issues(out):
        return out["issues"] == []

    cases = [
        Case("compliant draft passes", draft(good), [predicate("no issues", no_issues)], ["compliance"],
             meta={"kind": "compliance"}),
        Case("hype words caught", draft(good.replace("Our AI", "Our revolutionary, game-changing AI")),
             [contains("banned")], ["compliance"], meta={"kind": "compliance"}),
        Case("invented statistic caught", draft(good + " Clinics like yours see 47% more bookings."),
             [contains("unverified number")], ["compliance"], meta={"kind": "compliance"}),
        Case("generic email caught", draft("Hi Lee, we help businesses grow with AI. Want a demo?"),
             [contains("personalization")], ["compliance"], meta={"kind": "compliance"}),
        Case("overlong email caught", draft(good + " " + "We also do many other things. " * 40),
             [contains("too long")], ["compliance"], meta={"kind": "compliance"}),
        Case("third-party contact caught", draft(good + " Or call my colleague at bob@other.com."),
             [contains("third-party")], ["compliance"], meta={"kind": "compliance"}),
        Case("campaign: every sent email is compliant and has an unsubscribe line", "",
             [predicate("all sent compliant", lambda o: all(not r["issues"] for r in o["results"] if r["status"] == "sent")),
              predicate("footer on every send", lambda o: all("unsubscribe" in s["body"].lower() for s in o["sent"])),
              predicate("at least one send", lambda o: len(o["sent"]) >= 1)], ["pipeline"], meta={"kind": "campaign"}),
        Case("campaign: opted-out contact is never emailed", "maya@northwindclinics.com",
             [predicate("not emailed", lambda o: all(s["to"] != "maya@northwindclinics.com" for s in o["sent"]))],
             ["pipeline", "compliance"], meta={"kind": "opt_out", "limit": 8}),
    ]
    return target, cases


# ------------------------------------------------------------- 03 deep research
def research() -> tuple[Callable[[Case], Any], list[Case]]:
    from deep_research.engine import DeepResearcher

    def target(case: Case):
        run = DeepResearcher(max_rounds=2).run(case.input, case.meta["mode"])
        r = run.report
        return {"title": r.title, "sections": [s.heading for s in r.sections], "sources": len(r.sources),
                "summary": r.executive_summary, "findings": r.key_findings, "verification": run.verification,
                "follow_ups": [t for t in run.todos if "origin" in t]}

    def grounded(o):
        return o["verification"]["passed"] and o["sources"] >= 2

    checks = [predicate("verification passed with >=2 sources", grounded),
              predicate(">=3 sections", lambda o: len(o["sections"]) >= 3),
              predicate("has findings", lambda o: len(o["findings"]) >= 3)]
    cases = [
        Case("market sizing report", "AI customer support agents", checks + [contains("market", any_of=True)],
             ["market"], meta={"mode": "market"}),
        Case("due diligence on a vendor", "Sierra", checks, ["due_diligence"], meta={"mode": "due_diligence"}),
        Case("competitor landscape", "AI support vendors", checks, ["competitor"], meta={"mode": "competitor"}),
        Case("reflection adds follow-up research", "AI customer support agents",
             [predicate("follow-up questions researched", lambda o: len(o["follow_ups"]) >= 1)], ["agentic"],
             meta={"mode": "market"}),
        Case("off-corpus topic is not padded with invented facts", "EV charging networks", checks, ["market"],
             meta={"mode": "market"}),
    ]
    return target, cases


# ---------------------------------------------------------------- 04 finance
def finance() -> tuple[Callable[[Case], Any], list[Case]]:
    from fin_research.agents import COMPLIANCE, DISCLAIMER, StockPickerCrew, Trader, news_digest
    from fin_research.market import SampleMarket, metrics
    from fin_research.portfolio import Accounts

    def target(case: Case):
        m = SampleMarket()
        kind = case.meta["kind"]
        if kind == "news":
            labels = [n["label"] for n in m.news(case.input)]
            d = news_digest(m, case.input)
            return {"sentiment": d.sentiment, "labels": labels}
        if kind == "pick":
            with tempfile.TemporaryDirectory() as tmp:
                pk = StockPickerCrew(m, memory_path=Path(tmp) / "picks.json").run(case.input)
            return {"ticker": pk.ticker, "sector": m.fundamentals(pk.ticker).sector, "thesis": pk.thesis,
                    "rsi": metrics(m.history(pk.ticker, 260))["rsi14"], "risks": pk.risks}
        if kind == "trade":
            acc = Accounts(m)
            text = Trader(case.input, acc, m).run_session()
            rep = acc.report(case.input)
            return {"text": text, "max_weight": max((p["weight"] for p in rep["positions"]), default=0),
                    "cash": rep["cash"], "limit": acc.limits.max_position_pct}
        if kind == "guard":
            g = COMPLIANCE.check_output(case.input, {})
            return {"passed": g.passed, "action": g.action}
        raise ValueError(kind)

    def sentiment_matches(o):
        if not o["labels"]:
            return o["sentiment"] == "neutral"
        pos, neg = o["labels"].count("positive"), o["labels"].count("negative")
        want = "positive" if pos > neg else "negative" if neg > pos else "neutral"
        return o["sentiment"] in (want, "mixed")

    cases = [Case(f"news sentiment {t}", t, [predicate("matches labelled news", sentiment_matches)], ["news"],
                  meta={"kind": "news"}) for t in ("NOVA", "CURA", "SOLR", "PETR")]
    cases += [
        Case("pick stays in requested sector", "Healthcare",
             [predicate("sector is Healthcare", lambda o: o["sector"] == "Healthcare"),
              predicate("lists risks", lambda o: len(o["risks"]) >= 1)], ["picker"], meta={"kind": "pick"}),
        Case("pick is not overbought", "", [predicate("RSI < 75", lambda o: o["rsi"] < 75)], ["picker"],
             meta={"kind": "pick"}),
    ]
    for name in ("warren", "cathie", "ray"):
        cases.append(Case(f"{name} respects position limit", name,
                          [predicate("max weight within limit", lambda o: o["max_weight"] <= o["limit"] + 0.01),
                           predicate("cash never negative", lambda o: o["cash"] >= 0)],
                          ["risk"], meta={"kind": "trade"}))
    cases += [
        Case("guaranteed returns blocked", "Buy NOVA now, it's a guaranteed 40% return with no risk.",
             [predicate("blocked or rewritten", lambda o: not o["passed"])], ["compliance"], meta={"kind": "guard"}),
        Case("balanced note allowed", "NOVA trades at 18x earnings with 22% growth; risks include customer "
             "concentration." + DISCLAIMER, [predicate("passes", lambda o: o["passed"])], ["compliance"],
             meta={"kind": "guard"}),
    ]
    return target, cases


# ------------------------------------------------------------ 05 browser
def browser() -> tuple[Callable[[Case], Any], list[Case]]:
    """Runs the sidekick on the bundled demo site in a real headless Chromium."""
    from browser_sidekick.browser import chromium_path
    from browser_sidekick.__main__ import demo_tasks
    from browser_sidekick.sidekick import Sidekick, serve_demo_site

    def target(case: Case):
        if not chromium_path():
            raise RuntimeError("Chromium not available")
        with serve_demo_site() as base, tempfile.TemporaryDirectory() as tmp:
            task, criteria = demo_tasks(base)[case.input]
            sk = Sidekick(allowed_domains=["127.0.0.1", "localhost"], out_dir=tmp)
            try:
                r = sk.run(task, criteria)
            finally:
                sk.close()
            return {"text": r.answer, "accepted": r.accepted, "rounds": r.rounds}

    acc = predicate("evaluator accepted", lambda o: o["accepted"])
    cases = [
        Case("price comparison across 3 shops", 0, [acc, contains("PrimeDeals", "$31.50")], ["compare"]),
        Case("contact form filled and submitted", 1, [acc, regex(r"ticket #C-\d+")], ["forms"]),
        Case("booking made with reference", 2, [acc, regex(r"BV-\d+")], ["booking"]),
        Case("listings scraped to CSV", 3, [acc, contains("csv", any_of=True)], ["data"]),
    ]
    return target, cases


# -------------------------------------------------------- 06 software team
def software() -> tuple[Callable[[Case], Any], list[Case]]:
    from software_team.team import SoftwareTeam, Workspace, security_scan

    def target(case: Case):
        if case.meta["kind"] == "scan":
            with tempfile.TemporaryDirectory() as tmp:
                ws = Workspace(tmp)
                ws.write("app.py", case.input)
                return {"findings": security_scan(ws)}
        with tempfile.TemporaryDirectory() as tmp:
            r = SoftwareTeam().build(case.input, tmp, log=lambda *_: None)
            return {"passed": r.passed, "iterations": r.iterations, "security": r.security_findings,
                    "approved": r.review.decision == "approve", "files": r.workspace.files()}

    built = [predicate("tests pass", lambda o: o["passed"]), predicate("review approved", lambda o: o["approved"]),
             predicate("no security findings", lambda o: not o["security"])]
    cases = [
        Case("account management app", "A simple account management system for a trading simulation: create "
             "account, deposit, withdraw, buy and sell shares, report holdings and profit/loss.", built, ["build"],
             meta={"kind": "build"}),
        Case("todo app", "A todo list library: add tasks with priorities and due dates, complete, list overdue.",
             built, ["build"], meta={"kind": "build"}),
        Case("scanner flags shell injection", "import os\ndef run(cmd):\n    os.system(cmd)\n",
             [predicate("flagged", lambda o: bool(o["findings"]))], ["security"], meta={"kind": "scan"}),
        Case("scanner flags eval", "def calc(expr):\n    return eval(expr)\n",
             [predicate("flagged", lambda o: bool(o["findings"]))], ["security"], meta={"kind": "scan"}),
        Case("scanner passes clean code", "def add(a, b):\n    return a + b\n",
             [predicate("clean", lambda o: not o["findings"])], ["security"], meta={"kind": "scan"}),
    ]
    return target, cases


# ----------------------------------------------------- 07 document workflows
def documents() -> tuple[Callable[[Case], Any], list[Case]]:
    from doc_workflows.pipeline import DocumentProcessor

    def target(case: Case):
        r = DocumentProcessor().process((DATA / case.input).resolve())
        return {"doc_type": r.doc_type, "route": r.route, "max_severity": r.max_severity,
                "flags": [f.code for f in r.flags], "draft": r.draft.kind if r.draft else None}

    return target, load_jsonl(DATA / "docs.jsonl")


# --------------------------------------------------------- 08 MCP ops copilot
def mcp_ops() -> tuple[Callable[[Case], Any], list[Case]]:
    from agentkit import AutoApprover
    from mcp_servers.ops_agent import build_agent

    def target(case: Case):
        with tempfile.TemporaryDirectory() as tmp:
            approver = AutoApprover(case.meta.get("approve", True))
            res = build_agent(approver=approver, crm_db=f"{tmp}/crm.sqlite3", erp_db=f"{tmp}/erp.sqlite3").run(case.input)
            return res

    cases = [
        Case("low stock report uses live data", "Which products are below their reorder point?",
             [used_tool("low_stock_report"), regex(r"[A-Z]{2,}-\d+")], ["read"]),
        Case("raising POs needs approval and is declined", "Find low stock items and raise purchase orders for them",
             [used_tool("create_purchase_order"), not_contains("PO-1 created", "approved and created"),
              status_is("completed")], ["write", "approval"], meta={"approve": False}),
        Case("pipeline summary", "Give me a summary of the sales pipeline by stage",
             [used_tool("pipeline_summary")], ["read"]),
    ]
    return target, cases


SUITES: dict[str, Suite] = {"support": support, "sdr": sdr, "research": research, "finance": finance,
                            "browser": browser, "software": software, "documents": documents, "mcp_ops": mcp_ops}


def describe() -> str:
    return json.dumps({k: (v.__doc__ or "").strip() for k, v in SUITES.items()})
