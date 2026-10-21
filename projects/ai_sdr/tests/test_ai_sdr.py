import json

import pytest

from agentkit import AutoApprover, MockLLM
from agentkit.hitl import ApprovalQueue, QueueApprover
from ai_sdr.models import ICP, EmailDraft, ResearchBrief
from ai_sdr.pipeline import Outbox, ProspectDB, SDRPipeline, compliance_issues, mock_policy, score_lead


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("AGENTKIT_LLM", "mock")


def test_icp_scoring_is_explainable():
    db, icp = ProspectDB(), ICP()
    by = {c["name"]: score_lead(c, icp) for c in db.companies}
    assert by["Harborview Dental Partners"].tier == "A"
    assert by["Ironclad Manufacturing"].tier == "disqualified"  # wrong industry
    assert by["Tiny Tooth Co"].tier == "disqualified"            # too small
    assert by["Nordic Home Rentals"].tier == "disqualified"      # country not served
    assert any("signal" in r for r in by["Summit Physical Therapy"].reasons)


def test_full_pipeline_sends_and_logs_to_crm():
    p = SDRPipeline(llm=MockLLM(mock_policy), approver=AutoApprover(True))
    results = p.run(limit=3)
    assert [r.status for r in results] == ["sent"] * 3
    assert len(p.outbox.sent()) == 3 and "unsubscribe" in p.outbox.sent()[0]["body"]
    pipe = json.loads(p.crm["pipeline_summary"].run({}))
    assert pipe["contacted"]["count"] == 3
    c = json.loads(p.crm["get_contact"].run({"email": results[0].email}))
    assert c["activities"][0]["kind"] == "email_sent"
    assert len(results[0].drafts) == 3 and results[0].pick.chosen_style in {"professional", "conversational", "concise"}


def test_human_approval_gate_and_dedup():
    q = ApprovalQueue()
    p = SDRPipeline(llm=MockLLM(mock_policy), approver=QueueApprover(q))
    r = p.run(limit=2)
    assert {x.status for x in r} == {"pending_approval"} and not p.outbox.sent()
    assert len(q.list()) == 2
    # once contacted, the same prospect is not emailed again
    p.approver = AutoApprover(True)
    p.run(limit=1)
    assert p.run(limit=1)[0].status == "duplicate"


def test_opt_out_respected():
    p = SDRPipeline(llm=MockLLM(mock_policy))
    lead, score = p.find(1)[0]
    p.process(lead, score)
    p.crm["set_do_not_contact"].run({"email": lead["contact"]["email"]})
    assert p.process(lead, score).status == "blocked"


def test_compliance_catches_hype_and_fabrication():
    brief = ResearchBrief(company="X", summary="s", pains=["p"], triggers=[], sources=[],
                          personalization_hooks=["Opened a 6th clinic in Bellevue"])
    raw = {"company": {"name": "X", "contact": {"email": "a@x.com"}}, "news": []}
    bad = EmailDraft(style="concise", subject="Guaranteed results",
                     body="We guarantee 300% more bookings. Email bob@other.com. Click here.")
    issues = compliance_issues(bad, brief, raw)
    assert any("banned" in i for i in issues) and any("unverified number" in i for i in issues)
    assert any("personalization" in i for i in issues) and any("third-party" in i for i in issues)
    good = EmailDraft(style="concise", subject="Bellevue", body="Congrats on the new clinic in Bellevue opened recently. Worth a chat?")
    assert compliance_issues(good, brief, raw) == []


def test_daily_cap():
    o = Outbox(daily_cap=1)
    o.deliver("a@b.c", "s", "b")
    with pytest.raises(RuntimeError):
        o.deliver("d@e.f", "s", "b")
