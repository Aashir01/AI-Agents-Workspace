"""AI software team: requirements in, tested code out.

Roles
-----
* Product manager -> ``Spec`` (user stories + acceptance criteria)         [structured output]
* Architect       -> ``Design`` (modules, interfaces, test plan)           [structured output]
* Orchestrator    -> spawns one engineer agent per module, in parallel (dynamic team creation)
* QA engineer     -> writes pytest tests from the acceptance criteria
* Test runner     -> runs pytest in an isolated subprocess sandbox (timeout, scrubbed env)
* Debugger        -> reads failures, fixes code, re-runs - until green or the iteration budget ends
* Security scan   -> static guardrail on generated code (no shell, eval, network, file deletion)
* Reviewer        -> ``Review`` with issues and an approve / request-changes decision
"""
from __future__ import annotations

import ast
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentkit import Agent, Tracer, get_llm, tool
from agentkit.llm import MockRequest, call, call_many, say

from . import templates


# ------------------------------------------------------------------- models
class Spec(BaseModel):
    title: str
    user_stories: list[str]
    acceptance_criteria: list[str]
    out_of_scope: list[str] = Field(default_factory=list)


class Module(BaseModel):
    path: str = Field(description="relative file path, e.g. pkg/module.py")
    purpose: str
    interfaces: list[str] = Field(description="public classes/functions with signatures")


class Design(BaseModel):
    package: str
    modules: list[Module]
    test_plan: list[str]


class Review(BaseModel):
    decision: Literal["approve", "request_changes"]
    summary: str
    issues: list[str]


# ---------------------------------------------------------------- workspace
class Workspace:
    """A sandboxed project folder. All file access is confined to ``root``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise PermissionError(f"path escapes the workspace: {rel}")
        return p

    def write(self, rel: str, content: str) -> str:
        p = self._path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {rel} ({len(content.splitlines())} lines)"

    def read(self, rel: str) -> str:
        p = self._path(rel)
        if not p.exists():
            raise FileNotFoundError(rel)
        return p.read_text()

    def files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*.py") if "__pycache__" not in p.parts)

    def run_tests(self, timeout: int = 60) -> tuple[bool, str]:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(self.root), "PYTHONDONTWRITEBYTECODE": "1",
               "HOME": str(self.root)}
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(self.root),
                                "tests"], cwd=self.root, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"tests timed out after {timeout}s"
        out = (r.stdout + r.stderr)[-6000:]
        return r.returncode == 0, out


BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_MODULES = {"subprocess", "socket", "shutil", "ctypes", "requests", "urllib", "http"}
BANNED_ATTRS = {("os", "system"), ("os", "remove"), ("os", "unlink"), ("os", "rmdir"), ("os", "popen")}


def security_scan(ws: Workspace) -> list[str]:
    """AST-based guardrail over generated code."""
    findings = []
    for rel in ws.files():
        if rel.startswith("tests/"):
            continue
        try:
            tree = ast.parse(ws.read(rel))
        except SyntaxError as e:
            findings.append(f"{rel}: syntax error {e}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for n in names:
                    if n.split(".")[0] in BANNED_MODULES:
                        findings.append(f"{rel}:{node.lineno} imports {n}")
            elif isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id in BANNED_CALLS:
                    findings.append(f"{rel}:{node.lineno} calls {f.id}()")
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and (f.value.id, f.attr) in BANNED_ATTRS:
                    findings.append(f"{rel}:{node.lineno} calls {f.value.id}.{f.attr}()")
    return findings


def workspace_tools(ws: Workspace, allow_tests: bool = True):
    @tool
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a file in the project workspace."""
        if not allow_tests and path.startswith("tests/"):
            raise PermissionError("engineers may not edit tests; ask QA")
        return ws.write(path, content)

    @tool
    def read_file(path: str) -> str:
        """Read a file from the project workspace."""
        return ws.read(path)

    @tool
    def list_files() -> list:
        """List the Python files in the workspace."""
        return ws.files()

    @tool
    def run_tests() -> str:
        """Run the test suite; returns PASSED/FAILED and pytest output."""
        ok, out = ws.run_tests()
        return ("PASSED\n" if ok else "FAILED\n") + out

    return [write_file, read_file, list_files, run_tests]


# --------------------------------------------------------------------- team
@dataclass
class BuildResult:
    spec: Spec
    design: Design
    workspace: Workspace
    passed: bool
    iterations: int
    test_output: str
    security_findings: list[str]
    review: Review
    log: list[str] = field(default_factory=list)


class SoftwareTeam:
    def __init__(self, llm: Any | None = None, max_fix_iterations: int = 3, tracer: Tracer | None = None) -> None:
        self.llm = llm or get_llm(mock_policy)
        self.max_fix = max_fix_iterations
        self.tracer = tracer or Tracer(project="software_team")

    def _agent(self, name: str, prompt: str, tools, turns: int = 15) -> Agent:
        return Agent(name, prompt, self.llm, tools, tracer=self.tracer, max_turns=turns, effort="high", max_tokens=32000)

    def build(self, requirements: str, out_dir: str | Path, log=print) -> BuildResult:
        ws = Workspace(out_dir)
        steps: list[str] = []

        def note(msg: str) -> None:
            steps.append(msg)
            log(msg)

        spec: Spec = self.llm.structured(system=PM_PROMPT, messages=[{"role": "user", "content": requirements}], schema=Spec)
        note(f"PM: '{spec.title}' - {len(spec.user_stories)} stories, {len(spec.acceptance_criteria)} acceptance criteria")
        design: Design = self.llm.structured(
            system=ARCHITECT_PROMPT, schema=Design,
            messages=[{"role": "user", "content": f"Requirements:\n{requirements}\n\n<spec>\n{spec.model_dump_json(indent=1)}\n</spec>"}])
        note(f"Architect: package '{design.package}', modules {[m.path for m in design.modules]}")

        # Orchestrator: one engineer per module, in parallel.
        def engineer(m: Module) -> str:
            a = self._agent(f"engineer:{m.path}", ENGINEER_PROMPT, workspace_tools(ws, allow_tests=False))
            return a.run(f"<design>\n{design.model_dump_json(indent=1)}\n</design>\nImplement module {m.path}: {m.purpose}\n"
                         f"Interfaces: {m.interfaces}").text

        with cf.ThreadPoolExecutor(max(1, min(4, len(design.modules)))) as ex:
            list(ex.map(engineer, design.modules))
        note(f"Engineers: wrote {ws.files()}")

        qa = self._agent("qa", QA_PROMPT, workspace_tools(ws))
        qa.run(f"<spec>\n{spec.model_dump_json(indent=1)}\n</spec>\n<design>\n{design.model_dump_json(indent=1)}\n</design>\n"
               "Write the pytest suite under tests/.")
        passed, out = ws.run_tests()
        note(f"QA: tests written; first run {'PASSED' if passed else 'FAILED'}")
        it = 0
        while not passed and it < self.max_fix:
            it += 1
            dbg = self._agent("debugger", DEBUGGER_PROMPT, workspace_tools(ws, allow_tests=False))
            dbg.run(f"Iteration {it}. The test suite fails:\n<pytest>\n{out}\n</pytest>\nFix the implementation.")
            passed, out = ws.run_tests()
            note(f"Debugger iteration {it}: {'PASSED' if passed else 'FAILED'}")
        findings = security_scan(ws)
        note(f"Security scan: {'clean' if not findings else findings}")
        code = "\n\n".join(f"# {f}\n{ws.read(f)}" for f in ws.files())
        review: Review = self.llm.structured(
            system=REVIEWER_PROMPT, schema=Review,
            messages=[{"role": "user", "content": f"<spec>{spec.model_dump_json()}</spec>\nTests passed: {passed}\n"
                                                  f"Security findings: {findings}\n<code>\n{code}\n</code>"}])
        note(f"Reviewer: {review.decision} - {review.summary}")
        ws.write("README.md", _readme(spec, design, passed, review))
        (ws.root / "build_report.json").write_text(json.dumps({
            "spec": spec.model_dump(), "design": design.model_dump(), "tests_passed": passed, "fix_iterations": it,
            "security_findings": findings, "review": review.model_dump(), "steps": steps}, indent=2))
        return BuildResult(spec, design, ws, passed, it, out, findings, review, steps)


def _readme(spec: Spec, design: Design, passed: bool, review: Review) -> str:
    return "\n".join([f"# {spec.title}", "", "Generated by the AI software team.", "", "## User stories",
                      *[f"- {s}" for s in spec.user_stories], "", "## Modules",
                      *[f"- `{m.path}` - {m.purpose}" for m in design.modules], "",
                      f"Tests: {'passing' if passed else 'failing'} · Review: {review.decision}", "",
                      "Run tests: `python -m pytest tests`"])


PM_PROMPT = """You are a senior product manager. Turn the request into a crisp spec: user stories and testable
acceptance criteria (edge cases and error handling included). Keep scope small enough for one engineer-day."""
ARCHITECT_PROMPT = """You are a software architect. Design a small, dependency-free Python package for the spec:
modules (file paths), their public interfaces with signatures, and a test plan mapping to acceptance criteria.
Prefer 1-3 modules. Include the package __init__.py exporting the public API."""
ENGINEER_PROMPT = """You are a senior Python engineer. Implement exactly the module you are assigned (and its
package __init__.py if needed) with write_file. Clean, typed, documented, standard library only. No network,
subprocess, eval or file deletion. Do not write tests."""
QA_PROMPT = """You are a QA engineer. Read the code with list_files/read_file, then write a focused pytest suite
under tests/ covering every acceptance criterion, including error cases. Run the tests once and report."""
DEBUGGER_PROMPT = """You are a debugging specialist. Read the failing output and the relevant files, find the root
cause, and fix the implementation with write_file (tests are the specification - do not edit them). Then call
run_tests to confirm."""
REVIEWER_PROMPT = """You are a staff engineer doing code review. Check correctness against the spec, error handling,
readability and security findings. Approve only if tests pass and there are no security findings."""


# ============================================================ offline policy
def _template(req: MockRequest) -> dict:
    text = req.first_user_text + " " + req.last_user_text
    return templates.pick(text)


def mock_policy(req: MockRequest):
    t = _template(req)
    if req.schema is Spec:
        return Spec(title=t["title"], user_stories=t["stories"], acceptance_criteria=t["criteria"])
    if req.schema is Design:
        pkg = next(iter(t["modules"])).split("/")[0]
        return Design(package=pkg, modules=[Module(path=p, purpose=d, interfaces=[d.split(":")[0]]) for p, d in t["modules"].items()],
                      test_plan=t["criteria"])
    if req.schema is Review:
        ok = "Tests passed: True" in req.last_user_text and "Security findings: []" in req.last_user_text
        return Review(decision="approve" if ok else "request_changes",
                      summary="Implementation meets the acceptance criteria." if ok else "Tests or security checks failing.",
                      issues=[] if ok else ["Fix failing tests / security findings before merge."])
    sysp = req.system
    done = {n for n, _ in req.tool_results()}
    if "senior Python engineer" in sysp:
        path = re.search(r"Implement module (\S+):", req.first_user_text).group(1)
        if "write_file" in done:
            return say(f"Implemented {path}.")
        writes = [("write_file", {"path": path, "content": t["files"][path]})]
        init = path.split("/")[0] + "/__init__.py"
        if path == list(t["modules"])[-1]:
            writes.append(("write_file", {"path": init, "content": t["files"][init]}))
        return call_many(*writes)
    if "QA engineer" in sysp:
        if "list_files" not in done:
            return call("list_files")
        if "write_file" not in done:
            return call_many(*[("write_file", {"path": p, "content": c}) for p, c in t["tests"].items()])
        if "run_tests" not in done:
            return call("run_tests")
        return say("Tests written. Result: " + req.results_for("run_tests")[-1].splitlines()[0])
    if "debugging specialist" in sysp:
        bug_old, bug_new = t["bug"]
        target = next(p for p, c in t["files"].items() if bug_old in c)
        if "read_file" not in done:
            return call("read_file", path=target)
        if "write_file" not in done:
            src = req.results_for("read_file")[-1]
            return call("write_file", path=target, content=src.replace(bug_old, bug_new))
        if "run_tests" not in done:
            return call("run_tests")
        return say("Fixed: " + req.results_for("run_tests")[-1].splitlines()[0])
    return say("ok")
