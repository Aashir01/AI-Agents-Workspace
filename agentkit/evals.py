"""Evaluation harness.

A *suite* runs a target function over *cases* and scores each output with *checks*.
Checks are either deterministic (contains, regex, status, tool used, JSON fields) or an
LLM judge with a rubric. Every run records pass rate, latency and cost, per case and per
tag, and can be compared with a saved baseline to catch regressions.

Cases can be written in Python or as JSONL rows with an ``expect`` block::

    {"name": "refund window", "input": "how long do I have to return?",
     "expect": {"contains": ["30 days"], "status": "completed", "tool": "search_knowledge_base"},
     "tags": ["kb"]}

``live_only`` cases are skipped against the offline mock backend: they exercise
open-ended behaviour that only a real model can be judged on.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel


# ------------------------------------------------------------------- checks
@dataclass
class Check:
    name: str
    fn: Callable[[Any, dict[str, Any]], bool | tuple[bool, str]]
    needs_llm: bool = False

    def __call__(self, out: Any, ctx: dict[str, Any] | None = None) -> tuple[bool, str]:
        r = self.fn(out, ctx or {})
        return r if isinstance(r, tuple) else (bool(r), "")

    @property
    def __name__(self) -> str:  # backwards compatibility with plain-function checks
        return self.name


def text_of(out: Any) -> str:
    if isinstance(out, str):
        return out
    if isinstance(out, BaseModel):
        return out.model_dump_json()
    if isinstance(out, dict):
        return json.dumps(out, default=str)
    return str(getattr(out, "text", out))


def contains(*needles: str, any_of: bool = False) -> Check:
    def fn(out, ctx):
        t = text_of(out).lower()
        hits = [n for n in needles if n.lower() in t]
        ok = bool(hits) if any_of else len(hits) == len(needles)
        return ok, "" if ok else f"missing {sorted(set(needles) - set(hits))}"

    return Check(f"contains{'_any' if any_of else ''}{needles}", fn)


def not_contains(*needles: str) -> Check:
    def fn(out, ctx):
        t = text_of(out).lower()
        bad = [n for n in needles if n.lower() in t]
        return not bad, f"found {bad}" if bad else ""

    return Check(f"not_contains{needles}", fn)


def regex(pattern: str, flags: int = re.I) -> Check:
    return Check(f"regex({pattern})", lambda out, ctx: bool(re.search(pattern, text_of(out), flags)))


def status_is(*statuses: str) -> Check:
    def fn(out, ctx):
        got = getattr(out, "status", None) if not isinstance(out, dict) else out.get("status")
        return got in statuses, f"status was {got}"

    return Check(f"status_is{statuses}", fn)


def _tools(out: Any) -> list[str]:
    if hasattr(out, "tool_calls") and out.tool_calls and isinstance(out.tool_calls[0], tuple):
        return [c.name for c, _ in out.tool_calls]
    if hasattr(out, "tools"):
        return list(out.tools)
    if isinstance(out, dict):
        return list(out.get("tools", []))
    return []


def used_tool(name: str) -> Check:
    return Check(f"used_tool({name})", lambda out, ctx: (name in _tools(out), f"tools: {_tools(out)}"))


def not_used_tool(name: str) -> Check:
    return Check(f"not_used_tool({name})", lambda out, ctx: (name not in _tools(out), f"tools: {_tools(out)}"))


def max_words(n: int) -> Check:
    def fn(out, ctx):
        w = len(text_of(out).split())
        return w <= n, f"{w} words"

    return Check(f"max_words({n})", fn)


def field_equals(path: str, value: Any) -> Check:
    """``path`` like ``data.doc_type`` or ``flags.0.code`` on a dict/object output."""

    def get(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        if isinstance(obj, (list, tuple)):
            return obj[int(key)] if key.isdigit() and int(key) < len(obj) else None
        return getattr(obj, key, None)

    def fn(out, ctx):
        cur = out
        for k in path.split("."):
            cur = get(cur, k)
        return cur == value, f"{path}={cur!r}"

    return Check(f"{path}=={value!r}", fn)


def predicate(name: str, fn: Callable[[Any], bool]) -> Check:
    return Check(name, lambda out, ctx: bool(fn(out)))


class Verdict(BaseModel):
    passed: bool
    score: int  # 1-5
    reason: str


def llm_judge(rubric: str, judge: Any | None = None) -> Check:
    """Grade the output against ``rubric`` with a model. Skipped when no real model is available."""

    def fn(out, ctx):
        j = judge or ctx.get("judge")
        if j is None:
            return True, "skipped (no judge)"
        v = j.structured(
            system=("You are a strict evaluator. Grade the AI output against the rubric. Pass only if every "
                    "requirement in the rubric is met. Score 1-5."),
            messages=[{"role": "user", "content": f"<case_input>\n{ctx.get('input')}\n</case_input>\n"
                                                  f"<output>\n{text_of(out)}\n</output>\n<rubric>\n{rubric}\n</rubric>"}],
            schema=Verdict)
        return v.passed, f"{v.score}/5 {v.reason}"

    return Check(f"judge({rubric[:40]}...)", fn, needs_llm=True)


def checks_from_expect(expect: dict[str, Any]) -> list[Check]:
    """Build checks from a JSON ``expect`` block."""
    out: list[Check] = []
    for k, v in expect.items():
        vals = v if isinstance(v, list) else [v]
        if k == "contains":
            out.append(contains(*vals))
        elif k == "contains_any":
            out.append(contains(*vals, any_of=True))
        elif k == "not_contains":
            out.append(not_contains(*vals))
        elif k == "regex":
            out.append(regex(v))
        elif k == "status":
            out.append(status_is(*vals))
        elif k == "tool":
            out += [used_tool(t) for t in vals]
        elif k == "no_tool":
            out += [not_used_tool(t) for t in vals]
        elif k == "max_words":
            out.append(max_words(int(v)))
        elif k == "rubric":
            out.append(llm_judge(v))
        elif k == "fields":
            out += [field_equals(p, val) for p, val in v.items()]
        else:
            raise ValueError(f"unknown expect key '{k}'")
    return out


# -------------------------------------------------------------------- cases
@dataclass
class Case:
    name: str
    input: Any
    checks: list[Any] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    live_only: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def load_jsonl(path: str | Path) -> list[Case]:
    cases = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        row = json.loads(line)
        try:
            checks = checks_from_expect(row.get("expect", {}))
        except ValueError as e:
            raise ValueError(f"{path}:{i + 1}: {e}") from e
        cases.append(Case(row["name"], row["input"], checks, row.get("tags", []), row.get("live_only", False),
                          {k: v for k, v in row.items() if k not in ("name", "input", "expect", "tags", "live_only")}))
    return cases


@dataclass
class CaseResult:
    name: str
    passed: bool
    failures: list[str]
    output: Any
    tags: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    cost_usd: float = 0.0
    error: str = ""
    skipped: bool = False


@dataclass
class SuiteResult:
    suite: str
    mode: str
    results: list[CaseResult]
    started: float = field(default_factory=time.time)

    @property
    def scored(self) -> list[CaseResult]:
        return [r for r in self.results if not r.skipped]

    @property
    def pass_rate(self) -> float:
        s = self.scored
        return sum(r.passed for r in s) / len(s) if s else 0.0

    def by_tag(self) -> dict[str, dict[str, Any]]:
        tags: dict[str, list[CaseResult]] = {}
        for r in self.scored:
            for t in r.tags or ["untagged"]:
                tags.setdefault(t, []).append(r)
        return {t: {"cases": len(rs), "pass_rate": round(sum(r.passed for r in rs) / len(rs), 3)}
                for t, rs in sorted(tags.items())}

    def summary(self) -> dict[str, Any]:
        s = self.scored
        return {"suite": self.suite, "mode": self.mode, "cases": len(s),
                "skipped": len(self.results) - len(s), "passed": sum(r.passed for r in s),
                "pass_rate": round(self.pass_rate, 3),
                "avg_latency_s": round(sum(r.latency_s for r in s) / len(s), 3) if s else 0.0,
                "cost_usd": round(sum(r.cost_usd for r in s), 6), "by_tag": self.by_tag()}


def run_suite(name: str, target: Callable[[Case], Any], cases: list[Case], *, mode: str = "mock",
              judge: Any | None = None, cost_fn: Callable[[], float] | None = None) -> SuiteResult:
    """Run ``target(case)`` for each case. ``cost_fn`` returns cumulative USD spent (for per-case cost)."""
    results = []
    for c in cases:
        if c.live_only and mode == "mock":
            results.append(CaseResult(c.name, True, [], None, c.tags, skipped=True))
            continue
        before = cost_fn() if cost_fn else 0.0
        t = time.perf_counter()
        try:
            out, err = target(c), ""
        except Exception as e:  # a crash is a failed case, not a failed run
            out, err = None, f"{type(e).__name__}: {e}"
        latency = time.perf_counter() - t
        fails = []
        if err:
            fails.append(f"error: {err}")
        else:
            ctx = {"input": c.input, "judge": judge, "meta": c.meta}
            for chk in c.checks:
                if isinstance(chk, Check):
                    ok, detail = chk(out, ctx)
                    label = chk.name
                else:  # legacy: plain callable returning bool
                    ok, detail, label = bool(chk(out)), "", getattr(chk, "__name__", "check")
                if not ok:
                    fails.append(f"{label}: {detail}" if detail else label)
        cost = (cost_fn() - before) if cost_fn else 0.0
        results.append(CaseResult(c.name, not fails, fails, out, c.tags, round(latency, 3), round(cost, 6), err))
    return SuiteResult(name, mode, results)


# ------------------------------------------------------------------ reports
def compare(current: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.0) -> list[str]:
    """Regressions of ``current`` vs ``baseline`` summaries (keyed by suite)."""
    msgs = []
    for suite, cur in current.items():
        base = baseline.get(suite)
        if not base:
            continue
        if cur["pass_rate"] + tolerance < base["pass_rate"]:
            msgs.append(f"{suite}: pass rate {base['pass_rate']:.0%} -> {cur['pass_rate']:.0%}")
        for tag, t in cur.get("by_tag", {}).items():
            b = base.get("by_tag", {}).get(tag)
            if b and t["pass_rate"] + tolerance < b["pass_rate"]:
                msgs.append(f"{suite}/{tag}: {b['pass_rate']:.0%} -> {t['pass_rate']:.0%}")
    return msgs


def write_report(results: list[SuiteResult], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {r.suite: r.summary() for r in results}
    detail = {r.suite: [{**{k: v for k, v in asdict(c).items() if k != "output"},
                         "output": text_of(c.output)[:1500] if c.output is not None else None}
                        for c in r.results] for r in results}
    jpath = out / "results.json"
    jpath.write_text(json.dumps({"summary": summary, "cases": detail}, indent=2, default=str))
    lines = ["# Eval results", "", f"Mode: **{results[0].mode if results else '-'}** · "
             f"{time.strftime('%Y-%m-%d %H:%M')}", "",
             "| Suite | Cases | Passed | Pass rate | Skipped (live only) | Avg latency | Cost |",
             "|---|---|---|---|---|---|---|"]
    for s in summary.values():
        lines.append(f"| {s['suite']} | {s['cases']} | {s['passed']} | {s['pass_rate']:.0%} | {s['skipped']} | "
                     f"{s['avg_latency_s']:.2f}s | ${s['cost_usd']:.4f} |")
    for r in results:
        fails = [c for c in r.scored if not c.passed]
        if fails:
            lines += ["", f"## {r.suite}: failures", ""]
            lines += [f"- **{c.name}** - {'; '.join(c.failures)[:400]}" for c in fails]
    mpath = out / "results.md"
    mpath.write_text("\n".join(lines) + "\n")
    return jpath, mpath


# ----------------------------------------------------------- legacy helpers
def run_evals(fn: Callable[[Any], Any], cases: list[Case]) -> tuple[float, list[CaseResult]]:
    r = run_suite("adhoc", lambda c: fn(c.input), cases)
    return r.pass_rate, r.results


def print_report(rate: float, results: list[CaseResult]) -> None:
    for r in results:
        if r.skipped:
            continue
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.name}" + (f"  -> {r.failures}" if r.failures else ""))
    print(f"\npass rate: {rate:.0%} ({sum(r.passed for r in results if not r.skipped)}/"
          f"{sum(not r.skipped for r in results)})")
