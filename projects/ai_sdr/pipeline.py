"""AI SDR pipeline: find -> score -> research -> write (3 styles) -> pick -> comply -> approve -> send -> log to CRM.

The research step is an agent with tools (company profile, news, CRM lookup and,
with Claude, live web search). Writing uses structured outputs; three writer
personas draft in parallel and a sales-manager judge picks the best. Every email
passes compliance guardrails, a human approves each send, and every step is
logged to the CRM through its MCP server.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit import Agent, AutoApprover, BannedPhraseGuard, Tracer, get_llm, is_mock, tool
from agentkit.guardrails import find_pii
from agentkit.hitl import Approver
from agentkit.llm import MockRequest, call_many, say
from agentkit.mcp_bridge import tools_from_server
from mcp_servers import crm_server

from .models import ICP, EmailDraft, LeadScore, ManagerPick, ResearchBrief

DATA = Path(__file__).parent / "data" / "prospects.json"
WEB_SEARCH = {"type": "web_search_20260209", "name": "web_search", "max_uses": 3}
BANNED = ["guarantee", "100%", "risk-free", "act now", "limited time", "no obligation", "click here", "dear sir",
          "revolutionary", "game-changing", "game changer", "cutting-edge", "synergy", "skyrocket"]
STYLES = {
    "professional": "Formal, credible and specific. Lead with the business problem.",
    "conversational": "Warm, human and lightly witty. Sounds like a peer, not a vendor.",
    "concise": "Under 80 words. One observation, one value statement, one question.",
}


# ------------------------------------------------------------------- prospects
class ProspectDB:
    def __init__(self, path: Path = DATA) -> None:
        d = json.loads(Path(path).read_text())
        self.companies: list[dict[str, Any]] = d["companies"]
        self.news: dict[str, list[dict[str, str]]] = d["news"]

    def import_csv(self, path: str | Path) -> int:
        """Import prospects from a CSV export (name, domain, industry, size, country, contact_name, title, email)."""
        n = 0
        with open(path) as f:
            for r in csv.DictReader(f):
                self.companies.append({"name": r["name"], "domain": r["domain"], "industry": r["industry"],
                                       "size": int(r.get("size") or 0), "country": r.get("country", ""),
                                       "description": r.get("description", ""), "signals": [], "tech": [],
                                       "contact": {"name": r["contact_name"], "title": r["title"], "email": r["email"]}})
                n += 1
        return n

    def by_domain(self, domain: str) -> dict[str, Any] | None:
        return next((c for c in self.companies if c["domain"] == domain.lower().strip()), None)


def score_lead(c: dict[str, Any], icp: ICP) -> LeadScore:
    """Transparent rule-based ICP scoring - explainable to sales leadership."""
    reasons, s = [], 0
    if c["industry"] in icp.industries:
        s += 30
        reasons.append(f"target industry ({c['industry']})")
    else:
        return LeadScore(fit_score=0, tier="disqualified", reasons=[f"industry {c['industry']} not in ICP"])
    if icp.min_size <= c["size"] <= icp.max_size:
        s += 20
        reasons.append(f"company size {c['size']} in range")
    else:
        return LeadScore(fit_score=10, tier="disqualified", reasons=[f"size {c['size']} outside {icp.min_size}-{icp.max_size}"])
    if c["country"] in icp.countries:
        s += 10
        reasons.append(f"serviceable country ({c['country']})")
    else:
        return LeadScore(fit_score=15, tier="disqualified", reasons=[f"country {c['country']} not served"])
    title = c["contact"]["title"].lower()
    if any(t in title for t in icp.target_titles):
        s += 15
        reasons.append(f"buyer persona title ({c['contact']['title']})")
    sig_hits = [sig for sig in c.get("signals", []) if any(k in sig.lower() for k in icp.pain_keywords)]
    s += min(25, 10 * len(sig_hits))
    reasons += [f"signal: {x}" for x in sig_hits]
    tier = "A" if s >= 80 else "B" if s >= 60 else "C"
    return LeadScore(fit_score=min(s, 100), tier=tier, reasons=reasons)


# --------------------------------------------------------------------- outbox
class Outbox:
    """Send log with a daily cap. ``sender`` does the real delivery (file outbox, SMTP, SendGrid
    or Gmail - see ``agentkit.integrations.email_from_env``); without one, emails are only logged."""

    def __init__(self, path: str | Path = ":memory:", daily_cap: int = 50, sender: Any | None = None,
                 unsubscribe: str = "") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY, ts REAL, to_email TEXT, subject TEXT, body TEXT)")
        if "message_id" not in {r[1] for r in self.db.execute("PRAGMA table_info(outbox)")}:
            self.db.execute("ALTER TABLE outbox ADD COLUMN message_id TEXT")
        self.daily_cap = daily_cap
        self.lock = threading.Lock()  # leads are processed in parallel threads
        self.sender = sender
        self.unsubscribe = unsubscribe or os.getenv("SDR_UNSUBSCRIBE_URL", "")

    def deliver(self, to: str, subject: str, body: str) -> int:
        with self.lock:
            return self._deliver(to, subject, body)

    def _deliver(self, to: str, subject: str, body: str) -> int:
        sent_today = self.db.execute("SELECT COUNT(*) FROM outbox WHERE ts > ?", (time.time() - 86400,)).fetchone()[0]
        if sent_today >= self.daily_cap:
            raise RuntimeError(f"daily send cap of {self.daily_cap} reached")
        message_id = ""
        if self.sender is not None:
            from agentkit.integrations import EmailMessage

            message_id = self.sender.send(EmailMessage(to=to, subject=subject, body=body,
                                                       unsubscribe=self.unsubscribe))
        cur = self.db.execute("INSERT INTO outbox(ts,to_email,subject,body,message_id) VALUES (?,?,?,?,?)",
                              (time.time(), to, subject, body, message_id))
        self.db.commit()
        return int(cur.lastrowid)

    def sent(self) -> list[dict[str, Any]]:
        with self.lock:
            return self._sent()

    def _sent(self) -> list[dict[str, Any]]:
        return [dict(zip(["id", "ts", "to", "subject", "body", "message_id"], r))
                for r in self.db.execute("SELECT id, ts, to_email, subject, body, message_id FROM outbox")]


# ------------------------------------------------------------------ compliance
def compliance_issues(d: EmailDraft, brief: ResearchBrief, raw: dict[str, Any], product: str = "") -> list[str]:
    issues = []
    text = f"{d.subject}\n{d.body}"
    banned = BannedPhraseGuard(BANNED).check(text)
    if not banned.passed:
        issues.append(banned.reason)
    words = len(d.body.split())
    if words > 180:
        issues.append(f"too long ({words} words; max 180)")
    if len(d.subject) > 70:
        issues.append("subject over 70 characters")
    facts = (json.dumps(raw) + product).lower()
    for num in re.findall(r"\$?\d[\d,.]*%?", d.body):
        if num.strip("$%.,").lower() not in facts:
            issues.append(f"unverified number '{num}' (not in research)")
    if not any(_overlap(h, d.body) for h in brief.personalization_hooks):
        issues.append("no verified personalization hook referenced")
    foreign = [v for k, v in find_pii(d.body, {"email", "phone"}) if v.lower() != raw["company"]["contact"]["email"].lower()]
    if foreign:
        issues.append(f"contains third-party contact details {foreign}")
    return issues


def _overlap(hook: str, body: str) -> bool:
    hw = {w for w in re.findall(r"[a-z0-9]+", hook.lower()) if len(w) > 3}
    bw = set(re.findall(r"[a-z0-9]+", body.lower()))
    return len(hw & bw) >= min(3, max(1, len(hw) // 2))


FOOTER = "\n\n--\n{sender} · {company}\nNot relevant? Reply 'unsubscribe' and I won't email again."


# --------------------------------------------------------------------- results
@dataclass
class LeadResult:
    company: str
    contact: str
    email: str
    score: LeadScore
    status: str = "skipped"  # skipped | sent | pending_approval | blocked | duplicate
    brief: ResearchBrief | None = None
    drafts: list[EmailDraft] = field(default_factory=list)
    chosen: EmailDraft | None = None
    pick: ManagerPick | None = None
    issues: list[str] = field(default_factory=list)


class SDRPipeline:
    def __init__(self, icp: ICP | None = None, llm: Any | None = None, approver: Approver | None = None,
                 crm_db: str | Path | None = ":memory:", outbox: Outbox | None = None,
                 db: ProspectDB | None = None, tracer: Tracer | None = None, crm_sync: Any | None = None,
                 memory: Any | None = None) -> None:
        from agentkit.integrations.crm import crm_sync_from_env

        self.icp = icp or ICP()
        self.db = db or ProspectDB()
        self.llm = llm or get_llm(mock_policy)
        self.approver = approver or AutoApprover(True)
        self.outbox = outbox or Outbox()
        self.tracer = tracer or Tracer(project="ai_sdr")
        self.crm_sync = crm_sync or crm_sync_from_env()  # mirror into HubSpot when configured
        self.memory = memory
        self.crm_server = crm_server.create_server(crm_db, seed_data=False)
        self.crm = {t.name: t for t in tools_from_server(self.crm_server)}

    # --------------------------------------------------------------- steps
    def find(self, limit: int = 10, min_tier: str = "B") -> list[tuple[dict[str, Any], LeadScore]]:
        order = {"A": 0, "B": 1, "C": 2, "disqualified": 3}
        scored = [(c, score_lead(c, self.icp)) for c in self.db.companies]
        keep = [x for x in scored if order[x[1].tier] <= order[min_tier]]
        keep.sort(key=lambda x: -x[1].fit_score)
        return keep[:limit]

    def _research_agent(self) -> Agent:
        db = self.db
        get_contact = self.crm["get_contact"]

        @tool
        def company_profile(domain: str) -> dict:
            """Firmographics, description, buying signals and tech stack for a company domain."""
            c = db.by_domain(domain)
            if not c:
                raise ValueError(f"no profile for {domain}")
            return {k: c[k] for k in ("name", "domain", "industry", "size", "country", "description", "signals", "tech")}

        @tool
        def recent_news(company: str) -> list:
            """Recent news headlines about a company (date, headline, url)."""
            return db.news.get(company, [])

        @tool
        def crm_history(email: str) -> str:
            """Check the CRM for existing records / past outreach for this contact."""
            try:
                return get_contact.run({"email": email})
            except RuntimeError:
                return "No CRM record - net-new contact."

        return Agent("sdr-researcher", RESEARCH_PROMPT.format(product=self.icp.product), self.llm,
                     [company_profile, recent_news, crm_history],
                     server_tools=[] if is_mock(self.llm) else [WEB_SEARCH], tracer=self.tracer, max_turns=8)

    def research(self, c: dict[str, Any]) -> ResearchBrief:
        res = self._research_agent().run(
            f"Research {c['name']} ({c['domain']}) and contact {c['contact']['name']}, {c['contact']['title']} "
            f"<{c['contact']['email']}> for outbound about: {self.icp.product}")
        raw = {"company": c, "news": self.db.news.get(c["name"], [])}
        return self.llm.structured(
            system="Turn research notes into a factual brief. Only include facts present in the notes or raw data.",
            messages=[{"role": "user", "content": f"<notes>\n{res.text}\n</notes>\n<raw_data>\n{json.dumps(raw)}\n</raw_data>"}],
            schema=ResearchBrief)

    def write(self, c: dict[str, Any], brief: ResearchBrief, feedback: str = "") -> list[EmailDraft]:
        def one(style: str) -> EmailDraft:
            return self.llm.structured(
                system=WRITER_PROMPT.format(style=style, guide=STYLES[style], product=self.icp.product,
                                            sender=self.icp.sender_name, banned=", ".join(BANNED)),
                messages=[{"role": "user", "content": (
                    f"Recipient: {c['contact']['name']}, {c['contact']['title']} at {c['name']}\n"
                    f"<brief>\n{brief.model_dump_json(indent=1)}\n</brief>"
                    + (f"\nFix these compliance issues from the previous draft: {feedback}" if feedback else ""))}],
                schema=EmailDraft)

        with cf.ThreadPoolExecutor(3) as ex:
            return list(ex.map(one, STYLES))

    def pick(self, drafts: list[EmailDraft], brief: ResearchBrief) -> ManagerPick:
        listing = "\n\n".join(f"<{d.style}>\nSubject: {d.subject}\n{d.body}\n</{d.style}>" for d in drafts)
        return self.llm.structured(
            system=("You are a sales manager. Pick the cold email most likely to get a reply: specific, credible, "
                    "short, one clear ask, no hype."),
            messages=[{"role": "user", "content": f"<brief>{brief.model_dump_json()}</brief>\n\n{listing}"}],
            schema=ManagerPick)

    def _send_tool(self, c: dict[str, Any]):
        outbox, crm, sync, memory = self.outbox, self.crm, self.crm_sync, self.memory

        @tool(requires_approval=True)
        def send_email(to: str, subject: str, body: str) -> dict:
            """Send an email (requires human approval)."""
            mid = outbox.deliver(to, subject, body)
            crm["log_activity"].run({"email": to, "kind": "email_sent", "subject": subject, "body": body})
            crm["update_stage"].run({"email": to, "stage": "contacted"})
            sync.log_email(email=to, subject=subject, body=body)
            sync.set_stage(email=to, stage="contacted")
            if memory is not None:
                memory.remember(to, f"Sent cold email '{subject}'", kind="outreach", source="ai_sdr")
            return {"message_id": mid}

        return send_email

    # ----------------------------------------------------------------- run
    def process(self, c: dict[str, Any], score: LeadScore) -> LeadResult:
        ct = c["contact"]
        r = LeadResult(c["name"], ct["name"], ct["email"], score)
        existing = json.loads(self.crm["search_contacts"].run({"query": ct["email"]}))
        if existing and (existing[0]["do_not_contact"] or existing[0]["stage"] not in ("new", "researched")):
            r.status = "duplicate" if not existing[0]["do_not_contact"] else "blocked"
            r.issues = ["already in active sequence" if r.status == "duplicate" else "contact opted out"]
            return r
        self.crm["upsert_lead"].run({"company": c["name"], "domain": c["domain"], "name": ct["name"], "title": ct["title"],
                                     "email": ct["email"], "industry": c["industry"], "size": c["size"],
                                     "country": c["country"], "score": score.fit_score})
        self.crm_sync.upsert_lead(email=ct["email"], name=ct["name"], company=c["name"], title=ct["title"],
                                  domain=c["domain"])
        raw = {"company": c, "news": self.db.news.get(c["name"], [])}
        r.brief = self.research(c)
        self.crm["update_stage"].run({"email": ct["email"], "stage": "researched"})
        feedback = ""
        for _attempt in range(2):  # write -> pick -> comply, one revision round
            r.drafts = self.write(c, r.brief, feedback)
            r.pick = self.pick(r.drafts, r.brief)
            r.chosen = next(d for d in r.drafts if d.style == r.pick.chosen_style)
            r.issues = compliance_issues(r.chosen, r.brief, raw, self.icp.product)
            self.tracer.record("guardrail", "email_compliance", passed=not r.issues, issues=r.issues, company=c["name"])
            if not r.issues:
                break
            feedback = "; ".join(r.issues)
        if r.issues:
            r.status = "blocked"
            return r
        body = r.chosen.body + FOOTER.format(sender=self.icp.sender_name, company=self.icp.sender_company)
        send = self._send_tool(c)
        from agentkit.llm import ToolCall

        tc = ToolCall("manual", "send_email", {"to": ct["email"], "subject": r.chosen.subject, "body": body})
        ok = self.approver.approve(tc, reason=f"cold email to {ct['name']} at {c['name']}")
        self.tracer.record("approval", "send_email", approved=ok, to=ct["email"])
        if ok:
            send.run(tc.input)
            r.status = "sent"
        else:
            r.status = "pending_approval"
        return r

    def send_approved(self, queue: Any) -> list[dict[str, Any]]:
        """Send emails a reviewer approved in the dashboard (items queued by a ``QueueApprover``)."""
        sent = []
        for item in queue.claim("approval"):
            if item.payload.get("tool") != "send_email":
                continue
            args = item.payload["input"]
            self._send_tool({}).run(args)
            sent.append({"queue_id": item.id, "to": args["to"], "subject": args["subject"]})
        return sent

    def run(self, limit: int = 5, min_tier: str = "B", workers: int = 3) -> list[LeadResult]:
        leads = self.find(limit, min_tier)
        with cf.ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda x: self.process(*x), leads))


RESEARCH_PROMPT = """You are an SDR research analyst. Build a factual picture of a prospect so outreach can be
genuinely personal. Use company_profile, recent_news and crm_history (call them in parallel); use web_search if
available for anything recent. Report: what the company does, likely pains relevant to {product}, timely
triggers (funding, expansion, hiring, launches, complaints), and 2-4 specific hooks. Cite sources. Never
invent facts; if something is unknown, say so."""

WRITER_PROMPT = """You are an expert B2B SDR writing a first-touch cold email in a **{style}** style: {guide}
You sell: {product}. Sign as {sender}.
Rules: reference at least one specific hook from the brief, verbatim facts only (never invent numbers, names
or claims), 50-140 words, one low-friction call to action (a question), no attachments or links, plain text.
Never use: {banned}."""


# ============================================================= offline policy
# Offline research turns observed signals into pain phrases that read naturally inside an email sentence.
PAIN_PHRASES = {
    r"hold": "long phone hold times",
    r"difficult": "patients who can't get through after hours",
    r"backlog": "a growing backlog of requests",
    r"tripled": "support volume that spikes faster than the team can grow",
    r"slow": "slow replies to customer messages",
}


def mock_policy(req: MockRequest):
    if req.schema is ResearchBrief:
        raw = json.loads(re.search(r"<raw_data>\n(.*)\n</raw_data>", req.last_user_text, re.S).group(1))
        c = raw["company"]
        news = raw["news"]
        hooks = [s for s in c["signals"]] + [n["headline"] for n in news]
        return ResearchBrief(
            company=c["name"], summary=c["description"],
            pains=[PAIN_PHRASES[k] for s in c["signals"] for k in PAIN_PHRASES if re.search(k, s, re.I)]
            or ["front-desk teams stretched thin by calls and messages"],
            triggers=[n["headline"] for n in news] or c["signals"][:1],
            personalization_hooks=hooks[:4] or [c["description"]],
            sources=[f"company profile: {c['domain']}"] + [n["url"] for n in news])
    if req.schema is EmailDraft:
        style = re.search(r"\*\*(\w+)\*\* style", req.system).group(1)
        brief = ResearchBrief.model_validate_json(re.search(r"<brief>\n(.*)\n</brief>", req.last_user_text, re.S).group(1))
        first = re.search(r"Recipient: (\w+)", req.last_user_text).group(1)
        hook = brief.personalization_hooks[0].rstrip(".")
        pain = brief.pains[0].lower()
        if pain.rstrip(".") == hook.lower():
            pain = "front-desk teams stretched thin by calls and messages"
        sender = re.search(r"Sign as ([^.]+)\.", req.system).group(1)
        if style == "concise":
            body = (f"Hi {first},\n\nSaw this: \"{hook}\". Teams in that spot often struggle with {pain}. Our AI front desk "
                    f"answers every call and chat 24/7 and books straight into your calendar.\n\nWorth a quick look next week?\n\n{sender}")
            subj = f"{brief.company}: quick idea"
        elif style == "conversational":
            body = (f"Hi {first},\n\nCongrats on the momentum (\"{hook}\"). Growth like that usually means the phones "
                    f"get busier than the team can keep up with, and {pain} tends to follow.\n\nWe built an AI receptionist "
                    f"that picks up instantly, answers questions from your own policies, books appointments and hands "
                    f"anything tricky to your staff.\n\nOpen to seeing how it would work at {brief.company}?\n\n{sender}")
            subj = f"Busier phones at {brief.company}?"
        else:
            body = (f"Hello {first},\n\nI came across this update: \"{hook}\". Organisations at this stage often face "
                    f"{pain}, which costs bookings and reviews.\n\nOur platform provides an AI front desk that answers "
                    f"calls and messages around the clock, resolves routine questions from your documentation, books "
                    f"appointments and escalates to staff with full context.\n\nWould you be open to a short call to "
                    f"explore fit for {brief.company}?\n\nBest regards,\n{sender}")
            subj = f"Supporting the front desk at {brief.company}"
        return EmailDraft(style=style, subject=subj, body=body)
    if req.schema is ManagerPick:
        text = req.last_user_text
        lens = {s: len(re.search(rf"<{s}>(.*?)</{s}>", text, re.S).group(1).split()) for s in STYLES}
        best = min(lens, key=lambda s: abs(lens[s] - 90))
        return ManagerPick(chosen_style=best, rationale=f"{best} draft is specific and closest to the ideal ~90 words")
    # research agent
    if not req.tool_results():
        m = re.search(r"Research (.+?) \(([\w.-]+)\) and contact .*?<([^>]+)>", req.first_user_text)
        return call_many(("company_profile", {"domain": m.group(2)}), ("recent_news", {"company": m.group(1)}),
                         ("crm_history", {"email": m.group(3)}))
    notes = "\n".join(f"{n}: {r}" for n, r in req.tool_results())
    return say(f"Research notes:\n{notes}")
