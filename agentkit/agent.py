"""The agent loop: model -> tools -> model ... until the model answers.

Adds the production concerns around the raw loop:
input/output guardrails, approval gates on sensitive tools, human handoff,
turn limits, server tools (e.g. web search), and a full trace for audit.
"""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass, field
from typing import Any

from .guardrails import GuardOutcome, GuardrailPipeline
from .hitl import Approver, AutoApprover
from .llm import LLM, LLMResponse, ToolCall
from .tools import Tool, ToolInputError, ToolRegistry
from .tracing import Tracer


class HandoffRequested(Exception):
    """Raised by a tool to stop the loop and hand the conversation to a human."""

    def __init__(self, reason: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.payload = payload or {}


@dataclass
class AgentResult:
    text: str
    messages: list[dict[str, Any]]
    tool_calls: list[tuple[ToolCall, str]] = field(default_factory=list)
    status: str = "completed"  # completed | blocked | handoff | max_turns
    handoff_reason: str | None = None
    guard: GuardOutcome | None = None
    turns: int = 0

    def used(self, tool_name: str) -> bool:
        return any(c.name == tool_name for c, _ in self.tool_calls)


class Agent:
    def __init__(
        self,
        name: str,
        instructions: str,
        llm: LLM,
        tools: list[Tool] | None = None,
        *,
        server_tools: list[dict[str, Any]] | None = None,
        guardrails: GuardrailPipeline | None = None,
        approver: Approver | None = None,
        tracer: Tracer | None = None,
        max_turns: int = 12,
        effort: str | None = None,
        max_tokens: int = 16000,
        parallel_tools: bool = True,
        blocked_message: str | dict[str, str] = "Sorry, I can't help with that request.",
    ) -> None:
        self.name = name
        self.instructions = instructions
        self.llm = llm
        self.registry = ToolRegistry(tools)
        self.server_tools = server_tools or []
        self.guardrails = guardrails
        self.approver = approver or AutoApprover(True)
        self.tracer = tracer or Tracer()
        self.max_turns = max_turns
        self.effort = effort
        self.max_tokens = max_tokens
        self.parallel_tools = parallel_tools
        # A dict maps the guard that fired (e.g. "pii", "prompt_injection") to its reply; "default" is the fallback.
        self.blocked_message = blocked_message

    # ------------------------------------------------------------------ helpers
    def _blocked_text(self, outcome: Any) -> str:
        if isinstance(self.blocked_message, str):
            return self.blocked_message
        for r in getattr(outcome, "results", []):
            if not r.passed and r.guard in self.blocked_message:
                return self.blocked_message[r.guard]
        return self.blocked_message.get("default", "Sorry, I can't help with that request.")

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return self.registry.schemas() + self.server_tools

    def _call_llm(self, messages: list[dict[str, Any]]) -> LLMResponse:
        with self.tracer.span("llm", self.name, model=self.llm.model) as s:
            resp = self.llm.complete(system=self.instructions, messages=messages,
                                     tools=self._tool_schemas(), max_tokens=self.max_tokens, effort=self.effort)
            s.attrs.update(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
                           cost_usd=resp.usage.cost(self.llm.model), stop_reason=resp.stop_reason,
                           tools=[c.name for c in resp.tool_calls])
        return resp

    def _exec(self, call: ToolCall) -> tuple[str, bool]:
        t = self.registry.get(call.name)
        if t is None:
            return f"Error: unknown tool '{call.name}'", True
        if t.requires_approval:
            ok = self.approver.approve(call, reason=f"{self.name} wants to run {call.name}")
            self.tracer.record("approval", call.name, input=call.input, approved=ok)
            if not ok:
                return ("Not executed: a human reviewer declined or has not yet approved this action. "
                        "Tell the user it is pending human confirmation."), True
        with self.tracer.span("tool", call.name, input=call.input) as s:
            try:
                out = t.run(call.input)
                s.attrs["output_preview"] = out[:300]
                return out, False
            except HandoffRequested:
                raise
            except ToolInputError as e:
                s.attrs["error"] = str(e)
                return f"Error: {e}", True
            except Exception as e:  # tool failures go back to the model, not the user
                s.attrs["error"] = repr(e)
                return f"Error running {call.name}: {e}", True

    # ---------------------------------------------------------------------- run
    def run(self, user_input: str | list[dict[str, Any]], history: list[dict[str, Any]] | None = None,
            context: dict[str, Any] | None = None) -> AgentResult:
        messages: list[dict[str, Any]] = list(history or [])
        if isinstance(user_input, str):
            if self.guardrails:
                g = self.guardrails.check_input(user_input, context)
                self._trace_guard("input", g)
                if not g.passed:
                    status = "handoff" if g.action == "escalate" else "blocked"
                    return AgentResult(self._blocked_text(g), messages, status=status, guard=g,
                                       handoff_reason="; ".join(g.reasons) if status == "handoff" else None)
                user_input = g.text
            messages.append({"role": "user", "content": user_input})
        else:
            messages.extend(user_input)

        calls: list[tuple[ToolCall, str]] = []
        for turn in range(1, self.max_turns + 1):
            resp = self._call_llm(messages)
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":  # server tool loop hit its limit: resume
                continue
            if not resp.tool_calls:
                return self._finish(resp.text, messages, calls, turn, context)
            try:
                results = self._run_tools(resp.tool_calls)
            except HandoffRequested as h:
                calls += [(c, "handed off to a human") for c in resp.tool_calls]
                self.tracer.record("handoff", self.name, reason=h.reason, **h.payload)
                return AgentResult(h.payload.get("message", "I'm connecting you with a member of our team."),
                                   messages, calls, status="handoff", handoff_reason=h.reason, turns=turn)
            blocks = []
            for c, (out, is_err) in zip(resp.tool_calls, results):
                calls.append((c, out))
                blocks.append({"type": "tool_result", "tool_use_id": c.id, "content": out, "is_error": is_err})
            # All results for one assistant turn go back in a single user message.
            messages.append({"role": "user", "content": blocks})
        return AgentResult("I couldn't finish this task within my step limit.", messages, calls,
                           status="max_turns", turns=self.max_turns)

    def _run_tools(self, tcs: list[ToolCall]) -> list[tuple[str, bool]]:
        needs_approval = any((t := self.registry.get(c.name)) and t.requires_approval for c in tcs)
        if not self.parallel_tools or len(tcs) == 1 or needs_approval:
            return [self._exec(c) for c in tcs]
        with cf.ThreadPoolExecutor(max_workers=min(8, len(tcs))) as ex:
            return list(ex.map(self._exec, tcs))

    def _finish(self, text, messages, calls, turn, context) -> AgentResult:
        if self.guardrails and self.guardrails.output_guards:
            ctx = dict(context or {})
            ctx.setdefault("sources", [out for _, out in calls])
            ctx.setdefault("tools_used", [c.name for c, _ in calls])
            g = self.guardrails.check_output(text, ctx)
            self._trace_guard("output", g)
            if g.action == "block":
                return AgentResult(self._blocked_text(g), messages, calls, "blocked", guard=g, turns=turn)
            if g.action == "escalate":
                return AgentResult(g.text, messages, calls, "handoff", handoff_reason="; ".join(g.reasons),
                                   guard=g, turns=turn)
            text = g.text
        return AgentResult(text, messages, calls, "completed", turns=turn)

    def _trace_guard(self, stage: str, g: GuardOutcome) -> None:
        for r in g.results:
            self.tracer.record("guardrail", f"{stage}:{r.guard}", passed=r.passed, action=r.action, reason=r.reason)
