"""Shared ops store, queue claiming and OpenTelemetry export."""
from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentkit import Agent, ApprovalQueue, MockLLM, Tracer, call, say, tool
from agentkit import ops
from agentkit.telemetry import OTelExporter


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _agent(tracer):
    def policy(req):
        return say(f"sum is {req.results_for('add')[0]}") if req.called("add") else call("add", a=2, b=3)

    return Agent("calc", "Add numbers.", MockLLM(policy), [add], tracer=tracer)


def test_spans_land_in_ops_db_and_aggregate(tmp_path):
    db = tmp_path / "ops.sqlite3"
    tracer = Tracer(project="calc", exporters=[ops.SQLiteSpanExporter(db, "calc")])
    assert _agent(tracer).run("2+3?").text == "sum is 5"
    traces = ops.recent_traces(db)
    assert traces[0]["project"] == "calc" and traces[0]["llm_calls"] == 2 and traces[0]["tool_calls"] == 1
    spans = ops.trace_spans(db, tracer.trace_id)
    assert [s["kind"] for s in spans] == ["llm", "tool", "llm"]
    cost = ops.cost_by(db, "agent")
    assert cost[0]["project"] == "calc" and cost[0]["name"] == "calc" and cost[0]["llm_calls"] == 2


def test_env_switches_exporter_on(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTKIT_OPS_DB", str(tmp_path / "ops.sqlite3"))
    t = Tracer(project="p1")
    t.record("event", "hello")
    assert ops.recent_traces(tmp_path / "ops.sqlite3")[0]["project"] == "p1"


def test_queue_projects_and_claim(tmp_path):
    path = tmp_path / "ops.sqlite3"
    sdr, docs = ApprovalQueue(path, "ai_sdr"), ApprovalQueue(path, "doc_workflows")
    a = sdr.submit("email", {"to": "x@example.com"})
    docs.submit("document_review", {"path": "inv.pdf"})
    assert len(sdr.list()) == 1 and len(sdr.list(all_projects=True)) == 2
    sdr.resolve(a, "approved", reviewer="sam")
    claimed = sdr.claim("email")
    assert [c.id for c in claimed] == [a] and sdr.claim("email") == []
    assert sdr.get(a).status == "done"


def test_queue_migrates_old_schema(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE queue (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, status TEXT, payload TEXT, "
               "created REAL, resolution TEXT)")
    db.execute("INSERT INTO queue(kind,status,payload,created) VALUES ('handoff','pending','{}',0)")
    db.commit()
    db.close()
    q = ApprovalQueue(path)
    assert q.list()[0].project == "default"


def test_otel_export_uses_genai_conventions():
    mem = InMemorySpanExporter()
    otel = OTelExporter.with_exporter(mem, "calc")
    tracer = Tracer(project="calc", exporters=[otel])
    _agent(tracer).run("2+3?")
    spans = mem.get_finished_spans()
    llm = [s for s in spans if s.attributes["agentkit.kind"] == "llm"]
    assert llm and llm[0].attributes["gen_ai.system"] == "anthropic"
    assert llm[0].attributes["gen_ai.usage.input_tokens"] > 0
    assert any(s.attributes.get("gen_ai.tool.name") == "add" for s in spans)
    assert len({s.context.trace_id for s in spans}) == 1  # one conversation = one trace
