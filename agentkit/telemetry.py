"""OpenTelemetry export for agentkit traces.

Spans follow the OpenTelemetry GenAI semantic conventions (``gen_ai.*``), so they show
up properly in Jaeger, Grafana Tempo, Honeycomb, Datadog, or LLM-specific tools such
as Langfuse and Arize Phoenix that accept OTLP.

    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318     # e.g. Jaeger or Langfuse
    export OTEL_SERVICE_NAME=support-agent

Every Tracer then exports automatically (see ``agentkit.ops.default_exporters``).
Requires ``pip install -e ".[otel]"``.
"""
from __future__ import annotations

import os
import secrets
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, SpanKind, Status, StatusCode, TraceFlags

_KIND_OP = {"llm": "chat", "tool": "execute_tool", "agent": "invoke_agent"}


def _trace_id(agentkit_trace_id: str) -> int:
    """Map our short hex trace id onto a stable 128-bit OTel trace id."""
    try:
        return int(agentkit_trace_id.ljust(32, "0")[:32], 16) or 1
    except ValueError:
        return int.from_bytes(agentkit_trace_id.encode()[:16].ljust(16, b"\0"), "big") or 1


class OTelExporter:
    def __init__(self, provider: TracerProvider, project: str = "default") -> None:
        self.provider = provider
        self.project = project
        self.tracer = provider.get_tracer("agentkit")

    @classmethod
    def from_env(cls, project: str = "default") -> "OTelExporter":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return cls.with_exporter(OTLPSpanExporter(), project, batch=True)

    @classmethod
    def with_exporter(cls, exporter: SpanExporter, project: str = "default", batch: bool = False) -> "OTelExporter":
        resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", project),
                                    "agentkit.project": project})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter))
        return cls(provider, project)

    def export(self, span: Any) -> None:
        a = dict(span.attrs)
        parent = trace.set_span_in_context(NonRecordingSpan(SpanContext(
            trace_id=_trace_id(span.trace_id), span_id=secrets.randbits(64) or 1, is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED))))
        op = _KIND_OP.get(span.kind, span.kind)
        attrs: dict[str, Any] = {"agentkit.kind": span.kind, "agentkit.project": self.project,
                                 "agentkit.trace_id": span.trace_id, "gen_ai.operation.name": op}
        if span.kind == "llm":
            attrs.update({"gen_ai.system": "anthropic", "gen_ai.request.model": a.get("model", ""),
                          "gen_ai.usage.input_tokens": int(a.get("input_tokens", 0)),
                          "gen_ai.usage.output_tokens": int(a.get("output_tokens", 0)),
                          "gen_ai.agent.name": span.name, "agentkit.cost_usd": float(a.get("cost_usd", 0.0))})
            if a.get("stop_reason"):
                attrs["gen_ai.response.finish_reasons"] = [str(a["stop_reason"])]
        elif span.kind == "tool":
            attrs["gen_ai.tool.name"] = span.name
        for k, v in a.items():  # remaining attributes, flattened to strings where needed
            key = f"agentkit.{k}"
            if key in attrs or k in ("input_tokens", "output_tokens", "model", "cost_usd"):
                continue
            attrs[key] = v if isinstance(v, (str, bool, int, float)) else str(v)[:2000]
        start_ns = int(span.started * 1e9)
        end_ns = start_ns + int(span.duration_ms * 1e6)
        name = f"{op} {span.name}"
        kind = SpanKind.CLIENT if span.kind == "llm" else SpanKind.INTERNAL
        s = self.tracer.start_span(name, context=parent, kind=kind, attributes=attrs, start_time=start_ns)
        if "error" in a or a.get("passed") is False:
            s.set_status(Status(StatusCode.ERROR, str(a.get("error") or a.get("reason") or "")))
        s.end(end_time=end_ns)

    def flush(self) -> None:
        self.provider.force_flush()
