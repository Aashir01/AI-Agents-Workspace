"""Multi-agent crews and planner/orchestrator patterns.

* ``Crew``          - role-based agents executing ``Task``s sequentially; each task sees
  the outputs of the tasks it depends on (CrewAI-style).
* ``Orchestrator``  - a planner decomposes a goal into subtasks, dispatches them to
  worker agents in parallel (fan-out), then a synthesiser merges results (fan-in).
* ``Evaluator``     - worker/evaluator loop: retry until a judge accepts the output.
"""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel

from .agent import Agent, AgentResult


@dataclass
class Task:
    name: str
    description: str
    agent: Agent
    expected_output: str = ""
    depends_on: list[str] = field(default_factory=list)
    output_schema: type[BaseModel] | None = None
    # Optional deterministic post-step (e.g. write files, run tests).
    after: Callable[[Any], Any] | None = None


@dataclass
class TaskOutput:
    task: str
    text: str
    structured: BaseModel | None = None
    result: AgentResult | None = None
    extra: Any = None


class Crew:
    def __init__(self, tasks: list[Task], verbose: bool = False) -> None:
        self.tasks = tasks
        self.verbose = verbose
        self.outputs: dict[str, TaskOutput] = {}

    def _prompt(self, task: Task, inputs: dict[str, Any]) -> str:
        parts = [task.description.format(**inputs)]
        if task.expected_output:
            parts.append(f"Expected output: {task.expected_output}")
        for dep in task.depends_on:
            parts.append(f"<{dep}_output>\n{self.outputs[dep].text}\n</{dep}_output>")
        return "\n\n".join(parts)

    def kickoff(self, **inputs: Any) -> dict[str, TaskOutput]:
        for task in self.tasks:
            prompt = self._prompt(task, inputs)
            if self.verbose:
                print(f"\n=== {task.agent.name} :: {task.name} ===")
            if task.output_schema is not None:
                # Gather facts with tools first, then emit schema-validated output.
                res = task.agent.run(prompt) if task.agent.registry.schemas() else None
                facts = res.text if res else ""
                structured = task.agent.llm.structured(
                    system=task.agent.instructions,
                    messages=[{"role": "user", "content": prompt + (f"\n\nResearch notes:\n{facts}" if facts else "")}],
                    schema=task.output_schema,
                )
                out = TaskOutput(task.name, structured.model_dump_json(indent=2), structured, res)
            else:
                res = task.agent.run(prompt)
                out = TaskOutput(task.name, res.text, None, res)
            if task.after:
                out.extra = task.after(out)
            self.outputs[task.name] = out
            if self.verbose:
                print(out.text[:1500])
        return self.outputs


class Plan(BaseModel):
    subtasks: list[str]


class Orchestrator:
    """Planner -> parallel workers -> synthesiser."""

    def __init__(self, planner: Agent, worker_factory: Callable[[int], Agent], synthesizer: Agent,
                 max_workers: int = 4, max_subtasks: int = 6) -> None:
        self.planner = planner
        self.worker_factory = worker_factory
        self.synthesizer = synthesizer
        self.max_workers = max_workers
        self.max_subtasks = max_subtasks

    def plan(self, goal: str) -> list[str]:
        p: Plan = self.planner.llm.structured(
            system=self.planner.instructions,
            messages=[{"role": "user", "content": f"Break this goal into at most {self.max_subtasks} independent subtasks:\n{goal}"}],
            schema=Plan,
        )
        return p.subtasks[: self.max_subtasks]

    def run(self, goal: str) -> tuple[str, list[tuple[str, AgentResult]]]:
        subtasks = self.plan(goal)
        with cf.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = [ex.submit(self.worker_factory(i).run, st) for i, st in enumerate(subtasks)]
            results = [(st, f.result()) for st, f in zip(subtasks, futures)]
        notes = "\n\n".join(f"## {st}\n{r.text}" for st, r in results)
        final = self.synthesizer.run(f"Goal: {goal}\n\nWorker findings:\n{notes}")
        return final.text, results


class Verdict(BaseModel):
    accepted: bool
    feedback: str


class Evaluator:
    """Run ``worker`` until ``judge`` (an LLM with success criteria) accepts, up to ``max_rounds``."""

    def __init__(self, worker: Agent, judge_llm: Any, criteria: str, max_rounds: int = 3) -> None:
        self.worker, self.judge_llm, self.criteria, self.max_rounds = worker, judge_llm, criteria, max_rounds

    def run(self, task: str) -> tuple[AgentResult, list[Verdict]]:
        verdicts: list[Verdict] = []
        prompt = task
        result = self.worker.run(prompt)
        for _ in range(self.max_rounds):
            v: Verdict = self.judge_llm.structured(
                system=f"You evaluate whether an assistant completed a task. Success criteria:\n{self.criteria}",
                messages=[{"role": "user", "content": f"Task: {task}\n\nAssistant output:\n{result.text}"}],
                schema=Verdict, effort="low",
            )
            verdicts.append(v)
            if v.accepted:
                break
            prompt = f"{task}\n\nYour previous attempt was rejected. Evaluator feedback: {v.feedback}"
            result = self.worker.run(prompt)
        return result, verdicts
