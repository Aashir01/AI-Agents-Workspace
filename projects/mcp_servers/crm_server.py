"""CRM MCP server: companies, contacts, deals pipeline and activity log.

Exposes tools (search, upsert, stage changes, activity logging), a pipeline
resource, and a follow-up prompt template - usable by any MCP client (Claude
Desktop, Claude Code, the agents in this repo).
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .common import Guard, connect, rows

STAGES = ["new", "researched", "contacted", "replied", "meeting", "proposal", "won", "lost"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, domain TEXT,
    industry TEXT, size INTEGER, country TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS contacts (id INTEGER PRIMARY KEY AUTOINCREMENT, company_id INTEGER, name TEXT,
    title TEXT, email TEXT UNIQUE, linkedin TEXT, do_not_contact INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS deals (id INTEGER PRIMARY KEY AUTOINCREMENT, contact_id INTEGER UNIQUE, stage TEXT,
    score INTEGER, value REAL, owner TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS activities (id INTEGER PRIMARY KEY AUTOINCREMENT, contact_id INTEGER, ts REAL,
    kind TEXT, subject TEXT, body TEXT);
"""


def seed(db: sqlite3.Connection) -> None:
    if db.execute("SELECT COUNT(*) FROM companies").fetchone()[0]:
        return
    data = [
        ("Acme Dental Group", "acmedental.com", "healthcare", 120, "US",
         [("Priya Shah", "COO", "priya@acmedental.com")]),
        ("Northwind Logistics", "northwind.io", "logistics", 850, "US",
         [("Marcus Bell", "VP Operations", "marcus@northwind.io")]),
        ("Lumen Retail", "lumenretail.co", "retail", 300, "UK", [("Hannah Cole", "Head of CX", "hannah@lumenretail.co")]),
    ]
    for name, domain, ind, size, country, people in data:
        cid = db.execute("INSERT INTO companies(name,domain,industry,size,country) VALUES (?,?,?,?,?)",
                         (name, domain, ind, size, country)).lastrowid
        for pn, title, email in people:
            pid = db.execute("INSERT INTO contacts(company_id,name,title,email) VALUES (?,?,?,?)",
                             (cid, pn, title, email)).lastrowid
            db.execute("INSERT INTO deals(contact_id,stage,score,value,owner,updated) VALUES (?,?,?,?,?,?)",
                       (pid, "contacted", 60, 24000, "ai-sdr", time.time()))
    db.commit()


def create_server(db_path: str | Path | None = None, role: str | None = None, seed_data: bool = True) -> MCPServer:
    db = connect("crm", db_path)
    db.executescript(SCHEMA)
    if seed_data:
        seed(db)
    guard = Guard(db, "crm", role)
    mcp = MCPServer("crm", instructions="Company CRM. Search before creating records; never contact people flagged do_not_contact.")
    mcp.db = db  # type: ignore[attr-defined]

    def _contact(email: str) -> dict[str, Any] | None:
        r = db.execute("""SELECT c.*, co.name AS company, co.domain, co.industry, d.stage, d.score, d.value
                          FROM contacts c LEFT JOIN companies co ON co.id=c.company_id
                          LEFT JOIN deals d ON d.contact_id=c.id WHERE c.email=?""", (email.lower(),)).fetchone()
        return dict(r) if r else None

    @mcp.tool()
    @guard()
    def search_contacts(query: str = "", stage: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """Search contacts by name, email, company or industry; optionally filter by pipeline stage."""
        q = f"%{query.lower()}%"
        sql = """SELECT c.name, c.title, c.email, co.name AS company, co.industry, d.stage, d.score, c.do_not_contact
                 FROM contacts c LEFT JOIN companies co ON co.id=c.company_id LEFT JOIN deals d ON d.contact_id=c.id
                 WHERE (lower(c.name) LIKE ? OR lower(c.email) LIKE ? OR lower(co.name) LIKE ? OR lower(co.industry) LIKE ?)"""
        args: list[Any] = [q, q, q, q]
        if stage:
            sql += " AND d.stage=?"
            args.append(stage)
        return rows(db.execute(sql + " ORDER BY d.score DESC LIMIT ?", args + [limit]))

    @mcp.tool()
    @guard()
    def get_contact(email: str) -> dict[str, Any]:
        """Full record for one contact, including deal stage and recent activities."""
        c = _contact(email)
        if not c:
            raise ValueError(f"no contact with email {email}")
        c["activities"] = rows(db.execute("SELECT ts, kind, subject FROM activities WHERE contact_id=? ORDER BY ts DESC LIMIT 10",
                                          (c["id"],)))
        return c

    @mcp.tool()
    @guard(write=True)
    def upsert_lead(company: str, domain: str, name: str, title: str, email: str, industry: str = "",
                    size: int = 0, country: str = "", score: int = 0, notes: str = "") -> dict[str, Any]:
        """Create or update a company + contact + deal (stage 'new' for new leads). Idempotent on email."""
        email = email.lower()
        co = db.execute("SELECT id FROM companies WHERE name=?", (company,)).fetchone()
        if co:
            cid = co[0]
            db.execute("UPDATE companies SET domain=?, industry=COALESCE(NULLIF(?,''),industry), size=COALESCE(NULLIF(?,0),size), "
                       "country=COALESCE(NULLIF(?,''),country), notes=COALESCE(NULLIF(?,''),notes) WHERE id=?",
                       (domain, industry, size, country, notes, cid))
        else:
            cid = db.execute("INSERT INTO companies(name,domain,industry,size,country,notes) VALUES (?,?,?,?,?,?)",
                             (company, domain, industry, size, country, notes)).lastrowid
        ct = db.execute("SELECT id FROM contacts WHERE email=?", (email,)).fetchone()
        created = ct is None
        if ct:
            pid = ct[0]
            db.execute("UPDATE contacts SET name=?, title=?, company_id=? WHERE id=?", (name, title, cid, pid))
            db.execute("UPDATE deals SET score=MAX(score, ?), updated=? WHERE contact_id=?", (score, time.time(), pid))
        else:
            pid = db.execute("INSERT INTO contacts(company_id,name,title,email) VALUES (?,?,?,?)",
                             (cid, name, title, email)).lastrowid
            db.execute("INSERT INTO deals(contact_id,stage,score,value,owner,updated) VALUES (?,?,?,?,?,?)",
                       (pid, "new", score, 0, "ai-sdr", time.time()))
        db.commit()
        return {"created": created, **(_contact(email) or {})}

    @mcp.tool()
    @guard(write=True)
    def update_stage(email: str, stage: str, value: float = 0) -> dict[str, Any]:
        """Move a contact's deal to a pipeline stage (new, researched, contacted, replied, meeting, proposal, won, lost)."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        c = _contact(email)
        if not c:
            raise ValueError(f"no contact with email {email}")
        db.execute("UPDATE deals SET stage=?, value=CASE WHEN ?>0 THEN ? ELSE value END, updated=? WHERE contact_id=?",
                   (stage, value, value, time.time(), c["id"]))
        db.commit()
        return _contact(email) or {}

    @mcp.tool()
    @guard(write=True)
    def log_activity(email: str, kind: str, subject: str, body: str = "") -> dict[str, Any]:
        """Record an email/call/meeting/note against a contact."""
        c = _contact(email)
        if not c:
            raise ValueError(f"no contact with email {email}")
        if kind == "email_sent" and c["do_not_contact"]:
            raise PermissionError(f"{email} has opted out (do_not_contact)")
        aid = db.execute("INSERT INTO activities(contact_id,ts,kind,subject,body) VALUES (?,?,?,?,?)",
                         (c["id"], time.time(), kind, subject, body)).lastrowid
        db.commit()
        return {"activity_id": aid, "email": email, "kind": kind}

    @mcp.tool()
    @guard(write=True)
    def set_do_not_contact(email: str, reason: str = "unsubscribe") -> dict[str, Any]:
        """Flag a contact as opted-out of all outreach (GDPR / CAN-SPAM)."""
        db.execute("UPDATE contacts SET do_not_contact=1 WHERE email=?", (email.lower(),))
        db.commit()
        return {"email": email, "do_not_contact": True, "reason": reason}

    @mcp.tool()
    @guard()
    def pipeline_summary() -> dict[str, Any]:
        """Count and total value of deals per stage."""
        out = {s: {"count": 0, "value": 0.0} for s in STAGES}
        for r in db.execute("SELECT stage, COUNT(*), COALESCE(SUM(value),0) FROM deals GROUP BY stage"):
            out[r[0]] = {"count": r[1], "value": r[2]}
        return out

    @mcp.resource("crm://pipeline")
    def pipeline_resource() -> str:
        """Current pipeline as text."""
        s = pipeline_summary()
        return "\n".join(f"{k}: {v['count']} deals (${v['value']:,.0f})" for k, v in s.items())

    @mcp.prompt()
    def follow_up(email: str) -> str:
        """Draft a follow-up email for a contact using their CRM history."""
        return (f"Look up {email} with get_contact, read their activities, and draft a short, specific follow-up "
                "email that references the last interaction. Log it with log_activity(kind='note').")

    return mcp
