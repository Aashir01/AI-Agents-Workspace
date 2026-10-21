"""Tiny evaluation harness: run an agent over cases, score with checks, report pass rate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Case:
    name: str
    input: Any
    checks: list[Callable[[Any], bool]] = field(default_factory=list)


@dataclass
class CaseResult:
    name: str
    passed: bool
    failures: list[str]
    output: Any


def contains(*needles: str) -> Callable[[Any], bool]:
    def check(out: Any) -> bool:
        text = getattr(out, "text", str(out)).lower()
        return all(n.lower() in text for n in needles)

    check.__name__ = f"contains{needles}"
    return check


def status_is(status: str) -> Callable[[Any], bool]:
    def check(out: Any) -> bool:
        return getattr(out, "status", None) == status

    check.__name__ = f"status_is({status})"
    return check


def used_tool(name: str) -> Callable[[Any], bool]:
    def check(out: Any) -> bool:
        return out.used(name)

    check.__name__ = f"used_tool({name})"
    return check


def run_evals(fn: Callable[[Any], Any], cases: list[Case]) -> tuple[float, list[CaseResult]]:
    results = []
    for c in cases:
        out = fn(c.input)
        fails = [chk.__name__ for chk in c.checks if not chk(out)]
        results.append(CaseResult(c.name, not fails, fails, out))
    rate = sum(r.passed for r in results) / len(results) if results else 0.0
    return rate, results


def print_report(rate: float, results: list[CaseResult]) -> None:
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.name}" + (f"  -> {r.failures}" if r.failures else ""))
    print(f"\npass rate: {rate:.0%} ({sum(r.passed for r in results)}/{len(results)})")
