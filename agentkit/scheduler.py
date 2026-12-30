"""Scheduled agent runs: cron expressions, built-in jobs, delivery by email/Slack, run history.

    python -m agentkit.scheduler --config deploy/schedules.toml           # run forever
    python -m agentkit.scheduler --config deploy/schedules.toml --list    # show next run times
    python -m agentkit.scheduler --config deploy/schedules.toml --once competitor-report

Config (TOML)::

    timezone = "America/New_York"
    output_dir = "/data/reports"

    [[job]]
    name = "competitor-report"
    cron = "15 7 * * 1-5"                 # minute hour day-of-month month day-of-week
    run = "research_report"
    args = { topic = "AI customer support vendors", mode = "competitor" }
    deliver = ["email:ops@example.com", "slack"]

Built-in jobs: ``research_report``, ``portfolio_summary``, ``sdr_batch``, ``document_inbox``,
``evals``. Each returns markdown; it is saved under ``output_dir`` and then delivered. Runs are
recorded in the ops DB (``scheduler_runs``) so a restart never re-runs a job already done for
that slot, and failures are delivered as alerts instead of disappearing.

(For agents hosted on Anthropic's infrastructure, Managed Agents also offers scheduled
deployments; this module is for agents you host yourself.)
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sqlite3
import time
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

# ------------------------------------------------------------------- cron
_NAMES = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10,
          "nov": 11, "dec": 12, "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
_ALIASES = {"@hourly": "0 * * * *", "@daily": "0 0 * * *", "@midnight": "0 0 * * *", "@weekly": "0 0 * * 0",
            "@monthly": "0 0 1 * *", "@yearly": "0 0 1 1 *", "@annually": "0 0 1 1 *"}


def _field(spec: str, lo: int, hi: int) -> set[int]:
    out: set[int] = set()
    for part in spec.lower().split(","):
        step = 1
        if "/" in part:
            part, s = part.split("/", 1)
            step = int(s)
            if step < 1:
                raise ValueError(f"bad step in {spec!r}")
        if part in ("*", ""):
            a, b = lo, hi
        elif "-" in part:
            x, y = part.split("-", 1)
            a, b = int(_NAMES.get(x, x)), int(_NAMES.get(y, y))
        else:
            a = int(_NAMES.get(part, part))
            b = hi if step > 1 else a
        if a < lo or b > hi or a > b:
            raise ValueError(f"{spec!r} out of range {lo}-{hi}")
        out.update(range(a, b + 1, step))
    return out


@dataclass(frozen=True)
class Cron:
    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday
    dom_any: bool
    dow_any: bool

    @classmethod
    def parse(cls, expr: str) -> "Cron":
        e = _ALIASES.get(expr.strip(), expr.strip())
        parts = e.split()
        if len(parts) != 5:
            raise ValueError(f"cron needs 5 fields: {expr!r}")
        m, h, d, mo, w = parts
        wd = _field(w, 0, 7)
        wd = {0 if x == 7 else x for x in wd}
        return cls(expr, frozenset(_field(m, 0, 59)), frozenset(_field(h, 0, 23)), frozenset(_field(d, 1, 31)),
                   frozenset(_field(mo, 1, 12)), frozenset(wd), d == "*", w == "*")

    def _day_ok(self, t: dt.datetime) -> bool:
        dom, dow = t.day in self.days, (t.isoweekday() % 7) in self.weekdays
        if self.dom_any or self.dow_any:  # standard cron: if both are restricted, either may match
            return dom and dow
        return dom or dow

    def next_after(self, t: dt.datetime) -> dt.datetime:
        """First matching minute strictly after ``t`` (in t's timezone)."""
        t = (t + dt.timedelta(minutes=1)).replace(second=0, microsecond=0)
        for _ in range(400 * 24 * 60):
            if t.month not in self.months:
                t = (t.replace(day=1, hour=0, minute=0) + dt.timedelta(days=32)).replace(day=1)
                continue
            if not self._day_ok(t):
                t = (t + dt.timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if t.hour not in self.hours:
                t = (t + dt.timedelta(hours=1)).replace(minute=0)
                continue
            if t.minute not in self.minutes:
                t += dt.timedelta(minutes=1)
                continue
            return t
        raise ValueError(f"cron {self.expr!r} never fires")


# ------------------------------------------------------------------- jobs
JOBS: dict[str, Callable[..., str]] = {}


def job(name: str) -> Callable[[Callable[..., str]], Callable[..., str]]:
    def deco(fn: Callable[..., str]) -> Callable[..., str]:
        JOBS[name] = fn
        return fn

    return deco


@job("research_report")
def research_report(topic: str, mode: str = "market", rounds: int = 2) -> str:
    """Deep-research report (market sizing, competitor landscape or due diligence)."""
    from agentkit.reports import to_markdown
    from deep_research.engine import DeepResearcher

    run = DeepResearcher(max_rounds=rounds).run(topic, mode)
    v = run.verification
    note = (f"\n\n---\nSource check: {'passed' if v.get('passed') else 'NEEDS REVIEW'} - {v.get('sources_kept', 0)} "
            f"sources kept, removed {v.get('sources_removed') or 'none'}, unsupported numbers "
            f"{v.get('unsupported_numbers') or 'none'}")
    return to_markdown(run.report) + note


@job("portfolio_summary")
def portfolio_summary(db: str = "/data/accounts.sqlite3", accounts: list[str] | None = None,
                      watch: list[str] | None = None) -> str:
    """Morning summary: positions and P&L per account, news sentiment, risk alerts."""
    from fin_research.agents import DISCLAIMER, news_digest
    from fin_research.market import market_from_env
    from fin_research.portfolio import Accounts, AlertEngine

    m = market_from_env()
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    acc = Accounts(m, db)
    names = accounts or acc.accounts()
    lines = [f"# Morning portfolio summary - {dt.date.today().isoformat()}", ""]
    if not names:
        lines.append("_No accounts yet. Run `python -m fin_research trade` to create the simulated traders._")
    tickers: set[str] = set(watch or [])
    for n in names:
        r = acc.report(n)
        lines += [f"## {n}", f"Equity **${r['equity']:,.2f}** · cash ${r['cash']:,.2f}", "",
                  "| Ticker | Qty | Price | Weight | P&L |", "|---|---:|---:|---:|---:|"]
        for p in sorted(r["positions"], key=lambda p: -p["value"]):
            tickers.add(p["ticker"])
            lines.append(f"| {p['ticker']} | {p['qty']} | {p['price']:.2f} | {p['weight']:.1%} | {p['pnl_pct']:+.1%} |")
        alerts = AlertEngine(m, acc).scan(n, watch)
        lines += ["", "**Alerts:** " + ("; ".join(f"{a.severity} {a.ticker}: {a.message}" for a in alerts) or "none"), ""]
    if tickers:
        lines += ["## News", ""]
        for t in sorted(tickers):
            d = news_digest(m, t)
            lines.append(f"- **{t}** ({d.sentiment}): {d.summary}")
    return "\n".join(lines) + "\n\n" + DISCLAIMER.strip()


@job("sdr_batch")
def sdr_batch(limit: int = 20, crm_db: str = "/data/sdr_crm.sqlite3") -> str:
    """Research and draft outreach for the next leads; every email waits in the approval queue."""
    from agentkit.hitl import ApprovalQueue, QueueApprover
    from ai_sdr.pipeline import Outbox, SDRPipeline

    q = ApprovalQueue.shared("ai_sdr")
    Path(crm_db).parent.mkdir(parents=True, exist_ok=True)
    out = Outbox(Path(crm_db).with_name("outbox.sqlite3"))
    results = SDRPipeline(approver=QueueApprover(q), outbox=out, crm_db=crm_db).run(limit=limit)
    rows = [f"| {r.company} | {r.email} | {r.status} | {'; '.join(r.issues) or '-'} |" for r in results]
    pending = len(q.list(kind="approval"))
    return "\n".join([f"# Weekly SDR batch - {len(results)} leads", "",
                      f"{pending} email(s) are waiting for approval in the dashboard.", "",
                      "| Company | Contact | Status | Issues |", "|---|---|---|---|", *rows])


@job("document_inbox")
def document_inbox(folder: str | None = None) -> str:
    """Process new documents from the inbox (folder or IMAP); anything risky goes to review."""
    from agentkit.integrations.inbox import inbox_from_env
    from doc_workflows.pipeline import DocumentProcessor

    inbox = inbox_from_env(folder or os.getenv("DOC_INBOX", "/data/inbox"))
    proc = DocumentProcessor()
    rows = []
    for path in inbox.fetch():
        r = proc.process(path)
        rows.append(f"| {Path(path).name} | {r.doc_type} | {r.route} | {r.max_severity} | "
                    f"{', '.join(f.code for f in r.flags) or '-'} |")
    if not rows:
        return "# Document inbox\n\nNo new documents."
    return "\n".join(["# Document inbox", "", "| File | Type | Route | Severity | Flags |", "|---|---|---|---|---|", *rows])


@job("evals")
def evals(suites: list[str] | None = None, min_pass: float = 0.9) -> str:
    """Nightly eval run; fails (and alerts) if any suite drops below ``min_pass``."""
    import io
    from contextlib import redirect_stdout

    from agent_evals.__main__ import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main([*(["--suite", *suites] if suites else []), "--min-pass", str(min_pass),
                     "--out", os.getenv("EVALS_OUT", "/data/reports/evals")])
    if code:
        raise RuntimeError("evals below threshold\n" + buf.getvalue())
    return "# Nightly evals\n\n```\n" + buf.getvalue() + "```"


# ------------------------------------------------------------- scheduler
@dataclass
class Job:
    name: str
    cron: Cron
    run: str
    args: dict[str, Any] = field(default_factory=dict)
    deliver: list[str] = field(default_factory=list)
    enabled: bool = True


@dataclass
class Config:
    jobs: list[Job]
    tz: ZoneInfo
    output_dir: Path

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = tomllib.loads(Path(path).read_text())
        jobs = []
        for j in raw.get("job", []):
            if j["run"] not in JOBS:
                raise ValueError(f"job {j['name']!r}: unknown run type {j['run']!r} (known: {sorted(JOBS)})")
            jobs.append(Job(j["name"], Cron.parse(j["cron"]), j["run"], j.get("args", {}), j.get("deliver", []),
                            j.get("enabled", True)))
        if len({j.name for j in jobs}) != len(jobs):
            raise ValueError("job names must be unique")
        return cls(jobs, ZoneInfo(raw.get("timezone", "UTC")), Path(raw.get("output_dir", "reports/scheduled")))


class Scheduler:
    def __init__(self, config: Config, db: str | Path | None = None, notifier: Any | None = None,
                 sender: Any | None = None, clock: Callable[[], dt.datetime] | None = None) -> None:
        self.config = config
        path = str(db or os.getenv("AGENTKIT_OPS_DB") or ":memory:")
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.db.execute("CREATE TABLE IF NOT EXISTS scheduler_runs (job TEXT, slot TEXT, started REAL, finished REAL, "
                        "status TEXT, output TEXT, error TEXT, PRIMARY KEY (job, slot))")
        self._notifier, self._sender = notifier, sender
        self.clock = clock or (lambda: dt.datetime.now(self.config.tz))

    @property
    def notifier(self) -> Any:
        if self._notifier is None:
            from agentkit.integrations import notifier_from_env

            self._notifier = notifier_from_env()
        return self._notifier

    @property
    def sender(self) -> Any:
        if self._sender is None:
            from agentkit.integrations import email_from_env

            self._sender = email_from_env(self.config.output_dir / "outbox")
        return self._sender

    def next_runs(self) -> list[tuple[Job, dt.datetime]]:
        now = self.clock()
        return sorted(((j, j.cron.next_after(now)) for j in self.config.jobs if j.enabled), key=lambda x: x[1])

    def run_job(self, j: Job, slot: dt.datetime | None = None) -> dict[str, Any]:
        slot = slot or self.clock().replace(second=0, microsecond=0)
        key = slot.isoformat()
        try:
            self.db.execute("INSERT INTO scheduler_runs (job, slot, started, status) VALUES (?,?,?,'running')",
                            (j.name, key, time.time()))
            self.db.commit()
        except sqlite3.IntegrityError:
            return {"job": j.name, "slot": key, "status": "skipped"}  # already ran for this slot
        from agentkit.tracing import Tracer

        tracer = Tracer(project="scheduler")
        started = time.perf_counter()
        try:
            text = JOBS[j.run](**j.args)
            out = self.config.output_dir / j.name / f"{slot:%Y-%m-%d_%H%M}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            self._deliver(j, text, out)
            status, err = "ok", None
        except Exception as e:  # deliver the failure; never kill the loop
            out, status, err = None, "failed", f"{type(e).__name__}: {e}"
            try:
                self.notifier.notify(f"Scheduled job failed: {j.name}", err[:1500] + "\n" + traceback.format_exc()[-1500:])
            except Exception:
                pass
        tracer.record("agent", f"scheduled:{j.name}", duration_ms=round((time.perf_counter() - started) * 1000, 1),
                      status=status, error=err, output=str(out) if out else None)
        self.db.execute("UPDATE scheduler_runs SET finished=?, status=?, output=?, error=? WHERE job=? AND slot=?",
                        (time.time(), status, str(out) if out else None, err, j.name, key))
        self.db.commit()
        return {"job": j.name, "slot": key, "status": status, "output": str(out) if out else None, "error": err}

    def _deliver(self, j: Job, text: str, path: Path) -> None:
        title = text.splitlines()[0].lstrip("# ").strip() if text else j.name
        for target in j.deliver:
            if target == "slack" or target == "notify":
                self.notifier.notify(title, text[:2800] + ("\n…" if len(text) > 2800 else ""), fields={"file": str(path)})
            elif target.startswith("email:"):
                from agentkit.integrations import EmailMessage

                self.sender.send(EmailMessage(to=target[6:], subject=title, body=text,
                                              sender=os.getenv("EMAIL_FROM", "agents@localhost")))
            else:
                raise ValueError(f"unknown delivery target {target!r}")

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT job, slot, started, finished, status, output, error FROM scheduler_runs "
                               "ORDER BY started DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(["job", "slot", "started", "finished", "status", "output", "error"], r)) for r in rows]

    def tick(self, last: dt.datetime, now: dt.datetime) -> list[dict[str, Any]]:
        """Run every job whose slot falls in (last, now]. Catches up after a short downtime."""
        results = []
        for j in self.config.jobs:
            if not j.enabled:
                continue
            slot = j.cron.next_after(last)
            if slot <= now:
                results.append(self.run_job(j, slot))
        return results

    def forever(self) -> None:  # pragma: no cover - loop
        last = self.clock()
        print("scheduler started:", ", ".join(f"{j.name} next {t:%a %H:%M}" for j, t in self.next_runs()), flush=True)
        while True:
            nxt = min((t for _, t in self.next_runs()), default=None)
            wait = 60.0 if nxt is None else max(1.0, min(60.0, (nxt - self.clock()).total_seconds()))
            time.sleep(wait)
            now = self.clock()
            for r in self.tick(last, now):
                print(r, flush=True)
            last = now


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentkit.scheduler")
    bundled = Path(__file__).resolve().parents[1] / "deploy" / "schedules.toml"
    default = os.getenv("SCHEDULES") or ("deploy/schedules.toml" if Path("deploy/schedules.toml").exists() else str(bundled))
    ap.add_argument("--config", default=default)
    ap.add_argument("--list", action="store_true", help="show the next run of every job")
    ap.add_argument("--once", metavar="JOB", help="run one job now and exit")
    a = ap.parse_args(argv)
    s = Scheduler(Config.load(a.config))
    if a.list:
        for j, t in s.next_runs():
            print(f"{j.name:24} {j.cron.expr:16} next {t:%Y-%m-%d %H:%M %Z}  -> {', '.join(j.deliver) or 'file only'}")
        return 0
    if a.once:
        j = next((x for x in s.config.jobs if x.name == a.once), None)
        if j is None:
            ap.error(f"no job named {a.once!r}")
        r = s.run_job(j)
        print(r)
        return 0 if r["status"] == "ok" else 1
    s.forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
