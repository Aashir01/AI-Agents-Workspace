"""Cron parsing, catch-up without double runs, delivery, failure alerts and the built-in jobs."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from agentkit import scheduler as sch
from agentkit.scheduler import Config, Cron, Job, Scheduler

UTC = ZoneInfo("UTC")


def t(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s).replace(tzinfo=UTC)


@pytest.mark.parametrize("expr,after,expected", [
    ("13 7 * * 1-5", "2026-12-31 08:00", "2027-01-01 07:13"),   # Thu 08:00 -> Fri 07:13
    ("13 7 * * 1-5", "2027-01-01 08:00", "2027-01-04 07:13"),   # Fri -> skips weekend
    ("*/15 * * * *", "2026-12-30 10:07", "2026-12-30 10:15"),
    ("0 0 1 * *", "2026-12-15 00:00", "2027-01-01 00:00"),
    ("0 9 * * mon", "2026-12-30 10:00", "2027-01-04 09:00"),
    ("0 12 29 2 *", "2026-03-01 00:00", "2028-02-29 12:00"),    # leap day
    ("0 0 13 * 5", "2026-12-30 00:00", "2027-01-01 00:00"),     # dom OR dow (Friday) when both set
    ("@daily", "2026-12-30 10:00", "2026-12-31 00:00"),
])
def test_cron_next(expr, after, expected):
    assert Cron.parse(expr).next_after(t(after)) == t(expected)


@pytest.mark.parametrize("bad", ["* * * *", "61 * * * *", "* * * * 8", "*/0 * * * *", "5-1 * * * *"])
def test_cron_rejects_bad_expressions(bad):
    with pytest.raises(ValueError):
        Cron.parse(bad)


class Notes:
    def __init__(self):
        self.sent = []

    def notify(self, title, text, *, link="", fields=None):
        self.sent.append((title, text))


class Mail:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)
        return "id"


def test_tick_runs_due_jobs_once_and_delivers(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(sch.JOBS, "hello", lambda who="x": calls.append(who) or f"# Hello {who}\n\nbody")
    cfg = Config([Job("greet", Cron.parse("0 9 * * *"), "hello", {"who": "ops"}, ["slack", "email:ops@example.com"])],
                 UTC, tmp_path)
    notes, mail = Notes(), Mail()
    s = Scheduler(cfg, tmp_path / "ops.sqlite3", notifier=notes, sender=mail)
    assert s.tick(t("2026-12-30 08:58"), t("2026-12-30 08:59")) == []
    r = s.tick(t("2026-12-30 08:59"), t("2026-12-30 09:00"))
    assert r[0]["status"] == "ok" and calls == ["ops"]
    assert (tmp_path / "greet" / "2026-12-30_0900.md").read_text().startswith("# Hello ops")
    assert notes.sent[0][0] == "Hello ops" and mail.sent[0].to == "ops@example.com"
    # Restart and catch up over the same window: no second run for that slot.
    s2 = Scheduler(cfg, tmp_path / "ops.sqlite3", notifier=notes, sender=mail)
    assert s2.tick(t("2026-12-30 08:30"), t("2026-12-30 09:05"))[0]["status"] == "skipped" and calls == ["ops"]


def test_failures_alert_and_are_recorded(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("data source down")

    monkeypatch.setitem(sch.JOBS, "boom", boom)
    notes = Notes()
    s = Scheduler(Config([Job("b", Cron.parse("* * * * *"), "boom")], UTC, tmp_path), notifier=notes)
    r = s.run_job(s.config.jobs[0], t("2026-12-30 09:00"))
    assert r["status"] == "failed" and "data source down" in r["error"]
    assert "Scheduled job failed: b" == notes.sent[0][0] and s.history()[0]["status"] == "failed"


def test_config_loads_and_validates(tmp_path):
    cfg = Config.load("deploy/schedules.toml")
    assert {j.run for j in cfg.jobs} <= set(sch.JOBS) and len(cfg.jobs) == 5
    bad = tmp_path / "bad.toml"
    bad.write_text('[[job]]\nname="x"\ncron="* * * * *"\nrun="nope"\n')
    with pytest.raises(ValueError, match="unknown run type"):
        Config.load(bad)


def test_builtin_jobs_produce_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTKIT_OPS_DB", str(tmp_path / "ops.sqlite3"))
    rep = sch.research_report("AI customer support agents", "market", rounds=1)
    assert rep.startswith("# ") and "Source check: passed" in rep
    from fin_research.market import SampleMarket
    from fin_research.portfolio import Accounts

    acc = Accounts(SampleMarket(), tmp_path / "acc.sqlite3")
    acc.open("warren")
    acc.trade("warren", "NOVA", "buy", 50, "Test position for the morning summary")
    summ = sch.portfolio_summary(str(tmp_path / "acc.sqlite3"))
    assert "## warren" in summ and "| NOVA |" in summ and "not investment advice" in summ
    sdr = sch.sdr_batch(limit=2, crm_db=str(tmp_path / "crm.sqlite3"))
    assert "waiting for approval" in sdr
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "inv.txt").write_text(open("projects/doc_workflows/data/inbox/invoice_brightlight_88.txt").read())
    docs = sch.document_inbox(str(inbox))
    assert "invoice" in docs and "review" in docs
    assert sch.document_inbox(str(inbox)).endswith("No new documents.")
