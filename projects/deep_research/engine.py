"""Deep research engine.

A "deep agent" architecture:

1. **Plan**     - a planner writes a todo list of research questions + report outline (structured output).
2. **Research** - one sub-agent per question runs in parallel with search/read tools (live web search
                  and web fetch with Claude; a local corpus offline) and writes notes + sources to a
                  shared virtual filesystem.
3. **Reflect**  - a critic reads the notes, finds gaps and spawns follow-up questions (bounded rounds).
4. **Write**    - a writer turns the notes into a structured ``Report``.
5. **Verify**   - every cited source must come from the collected evidence; uncited claims are flagged.
6. **Deliver**  - Markdown, PDF and PowerPoint.

Modes: market research, due diligence, competitor monitoring (with change detection between runs).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentkit import Agent, KnowledgeBase, Tracer, get_llm, is_mock, tool
from agentkit.llm import MockRequest, call, say
from agentkit.rag import extractive_answer
from agentkit.reports import Report, Section, Source, Table, to_markdown, to_pdf, to_pptx

CORPUS = Path(__file__).parent / "data" / "corpus"
WEB_TOOLS = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 5},
             {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 3}]

MODES = {
    "market": ["market size and growth", "key players and competitive landscape", "pricing and business models",
               "customer adoption and demand drivers", "risks and regulation"],
    "due_diligence": ["company overview and founders", "business model and pricing", "market position versus competitors",
                      "recent developments", "key risks"],
    "competitor": ["competitor offerings and positioning", "pricing changes", "recent launches and announcements",
                   "customer sentiment"],
}


# ---------------------------------------------------------------- data models
class ResearchPlan(BaseModel):
    title: str
    questions: list[str] = Field(description="3-7 specific, independently researchable questions")
    outline: list[str] = Field(description="Report section headings")


class Gaps(BaseModel):
    follow_up_questions: list[str] = Field(description="Questions still unanswered; empty if coverage is sufficient")
    rationale: str


@dataclass
class Note:
    question: str
    findings: str
    sources: list[Source]


class VirtualFS:
    """Thread-safe scratch filesystem shared by the lead agent and its sub-agents."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self._lock = threading.Lock()

    def write(self, path: str, content: str) -> None:
        with self._lock:
            self.files[path] = content

    def read(self, path: str) -> str:
        return self.files.get(path, "")

    def ls(self, prefix: str = "") -> list[str]:
        return sorted(p for p in self.files if p.startswith(prefix))


@dataclass
class ResearchRun:
    topic: str
    mode: str
    plan: ResearchPlan
    notes: list[Note]
    report: Report
    todos: list[dict[str, str]]
    fs: VirtualFS
    verification: dict[str, Any] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)


# ----------------------------------------------------------------- the engine
class DeepResearcher:
    def __init__(self, llm: Any | None = None, corpus: Path | None = CORPUS, max_rounds: int = 2,
                 max_workers: int = 4, tracer: Tracer | None = None) -> None:
        self.llm = llm or get_llm(mock_policy)
        self.kb = KnowledgeBase.from_folder(corpus) if corpus else None
        self.max_rounds = max_rounds
        self.max_workers = max_workers
        self.tracer = tracer or Tracer(project="deep_research")

    # ------------------------------------------------------------- plan
    def plan(self, topic: str, mode: str) -> ResearchPlan:
        return self.llm.structured(
            system=PLANNER_PROMPT,
            messages=[{"role": "user", "content": f"Mode: {mode}\nSuggested angles: {MODES[mode]}\nTopic: {topic}"}],
            schema=ResearchPlan)

    # --------------------------------------------------------- research
    def _researcher(self, i: int) -> Agent:
        kb = self.kb
        tools = []
        if kb is not None:
            @tool
            def search_corpus(query: str) -> str:
                """Search the research library. Returns passages with their source title and URL."""
                hits = kb.search(query, k=4)
                return "\n\n".join(f"[{h.chunk.title} | {_url(kb, h.chunk.doc_id)}] {h.chunk.text}" for h in hits) or "no results"

            tools.append(search_corpus)
        server = [] if is_mock(self.llm) else WEB_TOOLS
        return Agent(f"researcher-{i}", RESEARCHER_PROMPT, self.llm, tools, server_tools=server,
                     tracer=self.tracer, max_turns=10, effort="medium")

    def research(self, questions: list[str], topic: str, fs: VirtualFS) -> list[Note]:
        def one(iq: tuple[int, str]) -> Note:
            i, q = iq
            res = self._researcher(i).run(f"Overall topic: {topic}\nResearch question: {q}")
            sources = _extract_sources(res.text) + [Source(title=c.get("title") or c.get("url"), url=c.get("url") or "")
                                                    for c in _citations(res)]
            note = Note(q, res.text, _dedupe(sources))
            fs.write(f"/notes/{i:02d}_{_slug(q)}.md", f"# {q}\n\n{res.text}")
            return note

        start = len(fs.ls("/notes/"))
        with cf.ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(one, [(start + i, q) for i, q in enumerate(questions)]))

    # ---------------------------------------------------------- reflect
    def reflect(self, topic: str, plan: ResearchPlan, notes: list[Note], round_no: int) -> Gaps:
        digest = "\n\n".join(f"## {n.question}\n{n.findings[:1500]}" for n in notes)
        return self.llm.structured(
            system=CRITIC_PROMPT,
            messages=[{"role": "user", "content": f"Topic: {topic}\nRound: {round_no}\nOutline: {plan.outline}\n\n{digest}"}],
            schema=Gaps, effort="medium")

    # ------------------------------------------------------------ write
    def write(self, topic: str, mode: str, plan: ResearchPlan, notes: list[Note]) -> Report:
        evidence = "\n\n".join(f"<note question=\"{n.question}\">\n{n.findings}\n</note>" for n in notes)
        sources = _dedupe([s for n in notes for s in n.sources])
        listing = "\n".join(f"- {s.title} {s.url}" for s in sources)
        return self.llm.structured(
            system=WRITER_PROMPT.format(mode=mode.replace("_", " ")),
            messages=[{"role": "user", "content": f"Title: {plan.title}\nOutline: {plan.outline}\n\n{evidence}\n\n<sources>\n{listing}\n</sources>"}],
            schema=Report, max_tokens=32000, effort="high")

    # ----------------------------------------------------------- verify
    @staticmethod
    def verify(report: Report, notes: list[Note]) -> dict[str, Any]:
        known = {s.url for n in notes for s in n.sources if s.url} | {s.title for n in notes for s in n.sources}
        unknown = [s.title for s in report.sources if s.url not in known and s.title not in known]
        report.sources = [s for s in report.sources if s.url in known or s.title in known]
        evidence = " ".join(n.findings for n in notes)
        numbers = set(re.findall(r"\d[\d,.]*", " ".join([report.executive_summary, *report.key_findings])))
        unsupported_numbers = sorted(n for n in numbers if n.strip(".,") not in evidence)
        return {"sources_kept": len(report.sources), "sources_removed": unknown, "unsupported_numbers": unsupported_numbers,
                "passed": not unknown and not unsupported_numbers}

    # -------------------------------------------------------------- run
    def run(self, topic: str, mode: str = "market", out_dir: str | Path | None = None,
            formats: tuple[str, ...] = ("md", "pdf", "pptx"), previous: str | Path | None = None) -> ResearchRun:
        fs = VirtualFS()
        with self.tracer.span("agent", "plan"):
            plan = self.plan(topic, mode)
        todos = [{"task": q, "status": "pending"} for q in plan.questions]
        fs.write("/plan.json", plan.model_dump_json(indent=2))
        notes = self.research(plan.questions, topic, fs)
        for t in todos:
            t["status"] = "done"
        for rnd in range(1, self.max_rounds):
            gaps = self.reflect(topic, plan, notes, rnd)
            self.tracer.record("event", "reflection", round=rnd, gaps=gaps.follow_up_questions)
            new = [q for q in gaps.follow_up_questions if q not in {n.question for n in notes}][:3]
            if not new:
                break
            todos += [{"task": q, "status": "done", "origin": f"reflection round {rnd}"} for q in new]
            notes += self.research(new, topic, fs)
        report = self.write(topic, mode, plan, notes)
        verification = self.verify(report, notes)
        run = ResearchRun(topic, mode, plan, notes, report, todos, fs, verification)
        if previous and Path(previous).exists():
            run.changes = diff_findings(json.loads(Path(previous).read_text()), report)
            if run.changes:
                report.sections.insert(0, Section(heading="What changed since the last report", body=
                                                  "New or changed findings compared with the previous run.", bullets=run.changes))
        if out_dir:
            run.files = self.export(run, out_dir, formats)
        return run

    @staticmethod
    def export(run: ResearchRun, out_dir: str | Path, formats=("md", "pdf", "pptx")) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = _slug(run.report.title)[:60]
        files: dict[str, Path] = {}
        if "md" in formats:
            files["md"] = out / f"{stem}.md"
            files["md"].write_text(to_markdown(run.report))
        if "pdf" in formats:
            files["pdf"] = to_pdf(run.report, out / f"{stem}.pdf")
        if "pptx" in formats:
            files["pptx"] = to_pptx(run.report, out / f"{stem}.pptx")
        files["json"] = out / f"{stem}.json"
        files["json"].write_text(run.report.model_dump_json(indent=2))
        return files


def diff_findings(prev: dict[str, Any], report: Report) -> list[str]:
    """Competitor monitoring: findings present now that weren't in the previous report."""
    old = {re.sub(r"\W+", " ", f.lower()).strip() for f in prev.get("key_findings", [])}
    return [f"NEW: {f}" for f in report.key_findings if re.sub(r"\W+", " ", f.lower()).strip() not in old]


# ------------------------------------------------------------------ prompts
PLANNER_PROMPT = """You are the lead analyst of a research firm. Plan a rigorous research project.
Write 3-7 specific questions that together answer the brief, each researchable independently by a separate
analyst, and a report outline. Prefer questions that produce numbers, named entities and dated facts."""

RESEARCHER_PROMPT = """You are a meticulous research analyst answering ONE question. Search broadly first, then
narrow; read primary sources when you can. Prefer recent (2025-2026) data. Write concise findings (150-300 words)
with specific figures, names and dates, and end with a 'Sources:' list formatted '- Title | URL'.
Never state a fact you did not find in a source; mark estimates as estimates."""

CRITIC_PROMPT = """You review research notes for coverage gaps against the outline. Return at most 3 follow-up
questions for material gaps (missing numbers, unexamined competitors, contradictory claims). Return an empty list
when the notes are sufficient for a decision-grade report or this is round 2 or later."""

WRITER_PROMPT = """You write decision-grade {mode} reports for executives. Use ONLY facts from the notes.
Structure: an executive summary (4-6 sentences, lead with the answer), 4-6 key findings with numbers, one section
per outline heading with 2-4 bullets, a comparison table where entities are compared, and 3-5 concrete
recommendations. List only sources from the provided <sources> list."""


# ------------------------------------------------------------------ helpers
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _url(kb: KnowledgeBase, doc_id: str) -> str:
    return kb.documents[doc_id].metadata.get("source_url", doc_id)


def _extract_sources(text: str) -> list[Source]:
    out = []
    for m in re.finditer(r"^-\s*(.+?)\s*\|\s*(https?://\S+)", text, re.M):
        out.append(Source(title=m.group(1).strip(), url=m.group(2).strip()))
    return out


def _citations(res) -> list[dict[str, Any]]:
    out = []
    for m in res.messages:
        for b in m.get("content", []) if isinstance(m.get("content"), list) else []:
            for c in getattr(b, "citations", None) or []:
                url = getattr(c, "url", None)
                if url:
                    out.append({"url": url, "title": getattr(c, "title", None)})
    return out


def _dedupe(sources: list[Source]) -> list[Source]:
    seen, out = set(), []
    for s in sources:
        k = s.url or s.title
        if k and k not in seen:
            seen.add(k)
            out.append(s)
    return out


# =============================================================== offline policy
_mock_kb: KnowledgeBase | None = None


def _kb() -> KnowledgeBase:
    global _mock_kb
    if _mock_kb is None:
        _mock_kb = KnowledgeBase.from_folder(CORPUS)
    return _mock_kb


def mock_policy(req: MockRequest):
    text = req.last_user_text
    if req.schema is ResearchPlan:
        topic = re.search(r"Topic: (.+)", text).group(1)
        mode = re.search(r"Mode: (\w+)", text).group(1)
        angles = MODES[mode]
        return ResearchPlan(title=f"{topic}: {mode.replace('_', ' ')} report",
                            questions=[f"{topic}: {a}" for a in angles[:4]],
                            outline=[a.capitalize() for a in angles[:4]])
    if req.schema is Gaps:
        rnd = int(re.search(r"Round: (\d+)", text).group(1))
        asked = " ".join(re.findall(r"^## (.+)$", text, re.M)).lower()
        topic = re.search(r"Topic: (.+)", text).group(1)
        missing = [a for a in MODES["market"] if a not in asked] if rnd == 1 else []
        return Gaps(follow_up_questions=[f"{topic}: {m}" for m in missing[:2]],
                    rationale="coverage check against standard market angles")
    if req.schema is Report:
        return _mock_report(text)
    # researcher agent
    q = re.search(r"Research question: (.+)", req.first_user_text).group(1)
    if not req.called("search_corpus"):
        return call("search_corpus", query=q)
    hits = _kb().search(q, k=4)
    angle = q.split(": ", 1)[-1]  # score sentences on the angle, not the (shared) topic words
    picks = extractive_answer(angle, hits, max_sentences=3)
    if not picks:
        return say("No reliable sources found for this question.\n\nSources:")
    findings = " ".join(s for s, _ in picks)
    srcs = {(c.title, _url(_kb(), c.doc_id)) for _, c in picks}
    return say(findings + "\n\nSources:\n" + "\n".join(f"- {t} | {u}" for t, u in sorted(srcs)))


def _mock_report(text: str) -> Report:
    title = re.search(r"Title: (.+)", text).group(1)
    notes = re.findall(r'<note question="(.+?)">\n(.*?)\n</note>', text, re.S)
    block = re.search(r"<sources>\n(.*?)</sources>", text, re.S)
    sources = [Source(title=t.strip(), url=u.strip())
               for t, u in re.findall(r"^- (.+?) (https?://\S+)$", block.group(1) if block else "", re.M)]
    sections, findings = [], []
    for q, body in notes:
        body = body.split("\n\nSources:")[0].strip()
        if body.startswith("No reliable"):
            continue
        sents = [s for s in re.split(r"(?<=[.!?])\s+", body) if s]
        heading = q.split(": ", 1)[-1].capitalize()
        sections.append(Section(heading=heading, body=sents[0], bullets=sents[1:]))
        if sents[0] not in findings:
            findings.append(sents[0])
    summary = " ".join(findings[:4]) or "Insufficient evidence was found."
    table = Table(title="Evidence coverage", columns=["Question", "Sources"],
                  rows=[[q.split(": ", 1)[-1], str(len(re.findall(r"^- ", b, re.M)))] for q, b in notes])
    return Report(title=title, subtitle=f"Prepared {date.today().isoformat()} by the deep research agent",
                  executive_summary=summary, key_findings=findings[:6], sections=sections, tables=[table],
                  recommendations=["Validate the top findings with two customer interviews before committing budget.",
                                   "Track the named competitors monthly using competitor-monitoring mode.",
                                   "Prioritise opportunities where the evidence shows outcome-based buying."],
                  sources=sources)
