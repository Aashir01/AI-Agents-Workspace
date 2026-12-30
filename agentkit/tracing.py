"""Lightweight tracing + audit trail.

Every LLM call, tool call, guardrail decision and human approval is recorded as a
span. Traces can be written as JSONL for audit (regulated industries need to show
*why* an agent did something) and summarised for cost/latency dashboards.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class Span:
    kind: str  # llm | tool | guardrail | approval | handoff | agent | event
    name: str
    trace_id: str
    started: float = field(default_factory=time.time)
    duration_ms: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)


class Tracer:
    def __init__(self, path: str | Path | None = None, trace_id: str | None = None, *, project: str = "default",
                 exporters: list[Any] | None = None) -> None:
        """``exporters`` receive every span (ops DB, OpenTelemetry...). By default they are
        switched on from the environment: ``AGENTKIT_OPS_DB`` and ``OTEL_EXPORTER_OTLP_ENDPOINT``."""
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.spans: list[Span] = []
        self.path = Path(path) if path else None
        self.project = project
        if exporters is None:
            from .ops import default_exporters

            exporters = default_exporters(project)
        self.exporters = exporters

    def new_trace(self, trace_id: str | None = None) -> str:
        """Start a new trace id (e.g. one per conversation or job) on a long-lived tracer."""
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        return self.trace_id

    def record(self, kind: str, name: str, **attrs: Any) -> Span:
        s = Span(kind, name, self.trace_id, attrs=_jsonable(attrs))
        self._emit(s)
        return s

    @contextmanager
    def span(self, kind: str, name: str, **attrs: Any) -> Iterator[Span]:
        s = Span(kind, name, self.trace_id, attrs=_jsonable(attrs))
        t = time.perf_counter()
        try:
            yield s
        except Exception as e:  # recorded, then re-raised
            s.attrs["error"] = repr(e)
            raise
        finally:
            s.duration_ms = round((time.perf_counter() - t) * 1000, 2)
            s.attrs = _jsonable(s.attrs)
            self._emit(s)

    def _emit(self, s: Span) -> None:
        self.spans.append(s)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(asdict(s)) + "\n")
        for exp in self.exporters:
            try:
                exp.export(s)
            except Exception:  # telemetry must never break the agent
                pass

    def summary(self) -> dict[str, Any]:
        llm = [s for s in self.spans if s.kind == "llm"]
        return {
            "trace_id": self.trace_id,
            "llm_calls": len(llm),
            "tool_calls": sum(1 for s in self.spans if s.kind == "tool"),
            "input_tokens": sum(s.attrs.get("input_tokens", 0) for s in llm),
            "output_tokens": sum(s.attrs.get("output_tokens", 0) for s in llm),
            "cost_usd": round(sum(s.attrs.get("cost_usd", 0.0) for s in llm), 6),
            "guardrail_blocks": sum(1 for s in self.spans if s.kind == "guardrail" and not s.attrs.get("passed", True)),
            "approvals": sum(1 for s in self.spans if s.kind == "approval"),
            "latency_ms": round(sum(s.duration_ms for s in llm), 1),
        }

    def of_kind(self, kind: str) -> list[Span]:
        return [s for s in self.spans if s.kind == kind]


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out
