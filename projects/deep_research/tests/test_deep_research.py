import json

import pytest
from pptx import Presentation

from agentkit import MockLLM
from agentkit.reports import Report, Source
from deep_research.engine import DeepResearcher, Note, diff_findings, mock_policy


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("AGENTKIT_LLM", "mock")


def test_full_run_produces_cited_report(tmp_path):
    r = DeepResearcher(MockLLM(mock_policy)).run("AI customer support agents", "market", tmp_path)
    assert len(r.notes) >= 4 and len(r.fs.ls("/notes/")) == len(r.notes)
    assert any("origin" in t for t in r.todos)  # reflection added follow-up research
    assert "$12 billion" in r.report.executive_summary + " ".join(r.report.key_findings)
    assert r.report.sources and all(s.url.startswith("https://example.org") for s in r.report.sources)
    assert r.verification["passed"], r.verification
    assert r.files["pdf"].stat().st_size > 1000
    assert len(Presentation(str(r.files["pptx"])).slides) >= 5
    assert "## Executive summary" in r.files["md"].read_text()


def test_due_diligence_mode():
    r = DeepResearcher(MockLLM(mock_policy)).run("Sierra", "due_diligence")
    text = json.dumps(r.report.model_dump())
    assert "Bret Taylor" in text or "outcomes" in text


def test_verifier_strips_invented_sources_and_numbers():
    notes = [Note("q", "The market is $12 billion.", [Source(title="Real", url="https://real.example")])]
    rep = Report(title="t", executive_summary="The market is $12 billion and will be $99 billion.",
                 sources=[Source(title="Real", url="https://real.example"), Source(title="Fake", url="https://fake")])
    v = DeepResearcher.verify(rep, notes)
    assert v["sources_removed"] == ["Fake"] and "99" in v["unsupported_numbers"] and not v["passed"]
    assert [s.title for s in rep.sources] == ["Real"]


def test_competitor_monitoring_diff(tmp_path):
    prev = {"key_findings": ["Old finding"]}
    rep = Report(title="t", executive_summary="s", key_findings=["Old finding", "Sierra launched voice agents"])
    assert diff_findings(prev, rep) == ["NEW: Sierra launched voice agents"]
    p = tmp_path / "prev.json"
    p.write_text(json.dumps(prev))
    r = DeepResearcher(MockLLM(mock_policy)).run("AI support vendors", "competitor", previous=p)
    assert r.changes and r.report.sections[0].heading.startswith("What changed")
