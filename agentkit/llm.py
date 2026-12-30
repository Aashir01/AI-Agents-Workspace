"""LLM backends.

Two interchangeable backends share one interface:

* ``ClaudeLLM``  - the Anthropic Messages API (adaptive thinking, effort control,
  prompt caching, server-side refusal fallbacks, structured outputs, server tools
  such as web search).
* ``MockLLM``    - a deterministic, offline backend driven by a *policy* function.
  Every project ships a policy that imitates sensible agent behaviour so demos and
  tests run with no API key and no network.

``get_llm()`` picks Claude when credentials are available and the mock otherwise.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output) - used for cost tracking in traces.
PRICING = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}

M = TypeVar("M", bound=BaseModel)


class RefusalError(RuntimeError):
    """Raised when the model (and every fallback) declined the request."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def cost(self, model: str) -> float:
        if model.startswith("mock"):
            return 0.0  # the offline backend costs nothing
        inp, out = PRICING.get(model, PRICING[DEFAULT_MODEL])
        # Cache reads bill at 0.1x the input rate.
        return (self.input_tokens * inp + self.cache_read_tokens * inp * 0.1 + self.output_tokens * out) / 1_000_000


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    # Content blocks to append verbatim as the assistant turn (keeps thinking blocks intact).
    content: list[Any] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)


class LLM(Protocol):
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 16000,
        effort: str | None = None,
    ) -> LLMResponse: ...

    def structured(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[M],
        max_tokens: int = 16000,
        effort: str | None = None,
    ) -> M: ...


# --------------------------------------------------------------------------- Claude
class ClaudeLLM:
    """Anthropic Messages API backend."""

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = None,
        use_fallbacks: bool = True,
        client: Any | None = None,
    ) -> None:
        import anthropic

        self.model = model or os.getenv("AGENTKIT_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.getenv("AGENTKIT_EFFORT", "high")
        self.use_fallbacks = use_fallbacks
        self.client = client or anthropic.Anthropic()

    def _system(self, system: str) -> list[dict[str, Any]]:
        # Stable system prompt first, cached; volatile content lives in messages.
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def complete(self, *, system, messages, tools=None, max_tokens=16000, effort=None) -> LLMResponse:
        params: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=self._system(system),
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": effort or self.effort},
        )
        if tools:
            params["tools"] = [_streamable(t) for t in tools]
        if self.use_fallbacks:
            params["betas"] = ["server-side-fallback-2026-07-01"]
            params["fallbacks"] = "default"
            stream_ctx = self.client.beta.messages.stream(**params)
        else:
            stream_ctx = self.client.messages.stream(**params)
        # Streaming avoids HTTP timeouts on long generations.
        with stream_ctx as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise RefusalError(getattr(msg, "stop_details", None) or "request declined")
        text_parts, calls, cites = [], [], []
        for block in msg.content:
            if block.type == "text":
                text_parts.append(block.text)
                for c in getattr(block, "citations", None) or []:
                    cites.append({"url": getattr(c, "url", None), "title": getattr(c, "title", None),
                                  "cited_text": getattr(c, "cited_text", None)})
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, _as_dict(block.input)))
        u = msg.usage
        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=calls,
            stop_reason=msg.stop_reason,
            content=list(msg.content),
            usage=Usage(u.input_tokens, u.output_tokens, getattr(u, "cache_read_input_tokens", 0) or 0),
            model=msg.model,
            citations=cites,
        )

    def structured(self, *, system, messages, schema, max_tokens=16000, effort=None):
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=max_tokens,
            system=self._system(system),
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": effort or self.effort},
            output_format=schema,
        )
        if resp.stop_reason == "refusal":
            raise RefusalError("structured request declined")
        return resp.parsed_output


def _streamable(tool: dict[str, Any]) -> dict[str, Any]:
    # Client tools stream their input eagerly; server tools (typed) are passed as-is.
    # Inputs are validated by the ToolRegistry before execution.
    if "input_schema" in tool and "type" not in tool:
        return {**tool, "eager_input_streaming": True}
    return tool


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {"__invalid_json__": value}
    return dict(value)


# --------------------------------------------------------------------------- Mock
@dataclass
class MockRequest:
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    schema: type[BaseModel] | None = None

    @property
    def tool_names(self) -> set[str]:
        return {t.get("name", "") for t in self.tools}

    @property
    def last_user_text(self) -> str:
        """Most recent plain-text user message (ignores tool results)."""
        for m in reversed(self.messages):
            if m["role"] != "user":
                continue
            if isinstance(m["content"], str):
                return m["content"]
            texts = [b.get("text", "") for b in m["content"] if isinstance(b, dict) and b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
        return ""

    @property
    def first_user_text(self) -> str:
        for m in self.messages:
            if m["role"] == "user":
                if isinstance(m["content"], str):
                    return m["content"]
                return "\n".join(b.get("text", "") for b in m["content"] if isinstance(b, dict) and b.get("type") == "text")
        return ""

    def tool_results(self) -> list[tuple[str, str]]:
        """(tool_name, result_text) for every tool result in the conversation, in order."""
        names: dict[str, str] = {}
        out: list[tuple[str, str]] = []
        for m in self.messages:
            if not isinstance(m["content"], list):
                continue
            for b in m["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    names[b["id"]] = b["name"]
                elif b.get("type") == "tool_result":
                    content = b.get("content", "")
                    if isinstance(content, list):
                        content = "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
                    out.append((names.get(b["tool_use_id"], "?"), str(content)))
        return out

    def results_for(self, tool: str) -> list[str]:
        return [r for n, r in self.tool_results() if n == tool]

    @property
    def last_tool_result(self) -> tuple[str, str] | None:
        last = self.messages[-1] if self.messages else None
        if last and last["role"] == "user" and isinstance(last["content"], list):
            res = self.tool_results()
            return res[-1] if res else None
        return None

    def called(self, tool: str) -> bool:
        return any(n == tool for n, _ in self.tool_results())


Policy = Callable[[MockRequest], "LLMResponse | BaseModel | dict | str"]


def say(text: str) -> LLMResponse:
    return LLMResponse(text=text, content=[{"type": "text", "text": text}])


def call(tool_name: str, /, **args: Any) -> LLMResponse:
    return call_many((tool_name, args))


def call_many(*calls: tuple[str, dict[str, Any]], text: str = "") -> LLMResponse:
    tcs = [ToolCall(f"toolu_{uuid.uuid4().hex[:12]}", n, a) for n, a in calls]
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": t.id, "name": t.name, "input": t.input} for t in tcs]
    return LLMResponse(text=text, tool_calls=tcs, stop_reason="tool_use", content=content)


class MockLLM:
    """Deterministic offline LLM. ``policy(request)`` returns the next response."""

    def __init__(self, policy: Policy | None = None, model: str = "mock-llm") -> None:
        self.policy = policy or (lambda req: say(f"(mock) {req.last_user_text[:200]}"))
        self.model = model
        self.calls: list[MockRequest] = []

    def _run(self, req: MockRequest):
        self.calls.append(req)
        out = self.policy(req)
        return out

    def complete(self, *, system, messages, tools=None, max_tokens=16000, effort=None) -> LLMResponse:
        out = self._run(MockRequest(system, list(messages), list(tools or [])))
        if isinstance(out, str):
            out = say(out)
        if not isinstance(out, LLMResponse):
            raise TypeError(f"mock policy returned {type(out)} for complete()")
        text_len = sum(len(json.dumps(m, default=str)) for m in messages)
        out.usage = Usage(input_tokens=text_len // 4, output_tokens=max(1, len(out.text) // 4))
        out.model = self.model
        return out

    def structured(self, *, system, messages, schema, max_tokens=16000, effort=None):
        out = self._run(MockRequest(system, list(messages), [], schema=schema))
        if isinstance(out, schema):
            return out
        if isinstance(out, dict):
            return schema.model_validate(out)
        if isinstance(out, str):
            return schema.model_validate_json(out)
        raise TypeError(f"mock policy returned {type(out)} for structured({schema.__name__})")


# --------------------------------------------------------------------------- factory
def claude_available() -> bool:
    if os.getenv("AGENTKIT_LLM", "").lower() == "mock":
        return False
    if os.getenv("AGENTKIT_LLM", "").lower() == "claude":
        return True
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def get_llm(policy: Policy | None = None, *, model: str | None = None, effort: str | None = None,
            worker: bool = False) -> LLM:
    """Return a Claude backend when credentials exist, else a MockLLM using ``policy``."""
    if claude_available():
        if worker and not model:
            model = os.getenv("AGENTKIT_WORKER_MODEL") or None
        return ClaudeLLM(model=model, effort=effort)
    return MockLLM(policy)


def is_mock(llm: Any) -> bool:
    return isinstance(llm, MockLLM)


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t
