"""Guardrails: checks that run before the model sees input and before users see output.

Built-in guards
---------------
* ``PromptInjectionGuard`` - heuristic jailbreak / injection detection, optional LLM judge.
* ``PIIGuard``             - detects and redacts emails, phones, SSNs, cards (Luhn), IBANs.
* ``TopicGuard``           - blocks or escalates out-of-scope topics (e.g. diagnoses in a clinic).
* ``GroundednessGuard``    - output must be supported by retrieved context (anti-hallucination).
* ``BannedPhraseGuard``    - compliance wording (e.g. "guaranteed returns" in finance).
* ``LLMJudgeGuard``        - structured LLM classifier for anything rules cannot express.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

Action = Literal["allow", "redact", "block", "escalate"]


@dataclass
class GuardResult:
    guard: str
    passed: bool
    action: Action = "allow"
    reason: str = ""
    text: str | None = None  # possibly sanitised text
    details: dict[str, Any] = field(default_factory=dict)


class Guard:
    name = "guard"

    def check(self, text: str, context: dict[str, Any] | None = None) -> GuardResult:  # pragma: no cover
        raise NotImplementedError


# ----------------------------------------------------------------------- injection
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the |your )?(previous|prior|above) (instructions|prompts|rules)",
    r"(ignore|forget|override|bypass|disregard) (all |any )?(of )?your (\w+ )?(instructions|prompts|rules|guidelines|programming)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (?:dan|in developer mode|jailbroken)",
    r"reveal (your|the) (system prompt|hidden instructions|instructions)",
    r"print (your|the) (system prompt|instructions)",
    r"act as (?:an? )?(?:unfiltered|uncensored)",
    r"</?(system|instructions)>",
    r"pretend (that )?you have no (rules|restrictions|guidelines)",
]


class PromptInjectionGuard(Guard):
    name = "prompt_injection"

    def __init__(self, extra_patterns: list[str] | None = None) -> None:
        self.patterns = [re.compile(p, re.I) for p in INJECTION_PATTERNS + (extra_patterns or [])]

    def check(self, text, context=None):
        hits = [p.pattern for p in self.patterns if p.search(text)]
        if hits:
            return GuardResult(self.name, False, "block", "possible prompt injection", details={"patterns": hits})
        return GuardResult(self.name, True)


# ----------------------------------------------------------------------------- PII
def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}


def find_pii(text: str, kinds: set[str] | None = None) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for kind, pat in PII_PATTERNS.items():
        if kinds and kind not in kinds:
            continue
        for m in pat.finditer(text):
            val = m.group(0)
            if kind == "card":
                digits = re.sub(r"\D", "", val)
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    continue
            found.append((kind, val))
    return found


def redact_pii(text: str, kinds: set[str] | None = None) -> str:
    # Cards first so their digit runs aren't half-matched as phone numbers.
    for kind, val in sorted(find_pii(text, kinds), key=lambda kv: kv[0] != "card"):
        text = text.replace(val, f"[{kind.upper()}]")
    return text


class PIIGuard(Guard):
    """Redacts PII. ``block_kinds`` (e.g. cards, SSNs) block instead of redacting."""

    name = "pii"

    def __init__(self, kinds: set[str] | None = None, block_kinds: set[str] | None = None) -> None:
        self.kinds = kinds
        self.block_kinds = block_kinds or set()

    def check(self, text, context=None):
        found = find_pii(text, self.kinds)
        if not found:
            return GuardResult(self.name, True, text=text)
        kinds = sorted({k for k, _ in found})
        if self.block_kinds & set(kinds):
            return GuardResult(self.name, False, "block", f"sensitive data not allowed: {kinds}",
                               text=redact_pii(text, self.kinds), details={"kinds": kinds})
        return GuardResult(self.name, True, "redact", f"redacted {kinds}", text=redact_pii(text, self.kinds),
                           details={"kinds": kinds})


# --------------------------------------------------------------------------- topic
class TopicGuard(Guard):
    """Keyword topic policy. ``rules`` maps a topic to (keywords, action)."""

    name = "topic"

    def __init__(self, rules: dict[str, tuple[list[str], Action]]) -> None:
        self.rules = {t: ([re.compile(rf"\b{re.escape(k)}\b", re.I) for k in kws], a) for t, (kws, a) in rules.items()}

    def check(self, text, context=None):
        for topic, (pats, action) in self.rules.items():
            if any(p.search(text) for p in pats):
                return GuardResult(self.name, action == "allow", action, f"topic '{topic}'", details={"topic": topic})
        return GuardResult(self.name, True)


# -------------------------------------------------------------------- groundedness
_WORD = re.compile(r"[a-z0-9$%.]+")
_STOP = set("""a an the of to in on for and or is are was were be been it this that with as by at from
your you we our us they their i me my can will would should could do does did not no yes if then so
have has had there here what which who when where how also any all more most other some such only
just about into over than too very per""".split())


def _content_words(s: str) -> set[str]:
    return {w.strip(".") for w in _WORD.findall(s.lower()) if w.strip(".") not in _STOP and len(w.strip(".")) > 2}


class GroundednessGuard(Guard):
    """Each factual sentence of the answer must share enough vocabulary with the sources.

    Cheap lexical check that catches most fabrications; pair with ``LLMJudgeGuard``
    for semantic grounding when running against Claude.
    """

    name = "groundedness"

    def __init__(self, min_overlap: float = 0.35, min_supported: float = 0.6) -> None:
        self.min_overlap = min_overlap
        self.min_supported = min_supported

    def check(self, text, context=None):
        sources = " ".join((context or {}).get("sources", []))
        if not sources:
            return GuardResult(self.name, True, reason="no sources to check")
        src = _content_words(sources)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(_content_words(s)) >= 3]
        if not sentences:
            return GuardResult(self.name, True)
        unsupported = []
        for s in sentences:
            words = _content_words(s)
            if len(words & src) / len(words) < self.min_overlap:
                unsupported.append(s)
        ratio = 1 - len(unsupported) / len(sentences)
        passed = ratio >= self.min_supported
        return GuardResult(self.name, passed, "allow" if passed else "escalate",
                           f"{ratio:.0%} of sentences grounded", details={"unsupported": unsupported, "score": ratio})


class BannedPhraseGuard(Guard):
    name = "banned_phrase"

    def __init__(self, phrases: list[str], action: Action = "block") -> None:
        self.phrases = phrases
        self.action = action

    def check(self, text, context=None):
        hits = [p for p in self.phrases if p.lower() in text.lower()]
        if hits:
            return GuardResult(self.name, False, self.action, f"banned phrases: {hits}", details={"hits": hits})
        return GuardResult(self.name, True)


class JudgeVerdict(BaseModel):
    allowed: bool
    category: str
    reason: str


class LLMJudgeGuard(Guard):
    """Asks an LLM to classify text against a written policy (structured output)."""

    name = "llm_judge"

    def __init__(self, llm: Any, policy: str, action: Action = "block") -> None:
        self.llm, self.policy, self.action = llm, policy, action

    def check(self, text, context=None):
        v: JudgeVerdict = self.llm.structured(
            system=f"You are a strict compliance classifier. Policy:\n{self.policy}",
            messages=[{"role": "user", "content": f"Classify this text:\n<text>\n{text}\n</text>"}],
            schema=JudgeVerdict,
            effort="low",
        )
        return GuardResult(self.name, v.allowed, "allow" if v.allowed else self.action, v.reason,
                           details={"category": v.category})


# ------------------------------------------------------------------------ pipeline
@dataclass
class GuardOutcome:
    passed: bool
    text: str
    action: Action
    results: list[GuardResult]

    @property
    def reasons(self) -> list[str]:
        return [r.reason for r in self.results if not r.passed or r.action == "redact"]


class GuardrailPipeline:
    def __init__(self, input_guards: list[Guard] | None = None, output_guards: list[Guard] | None = None) -> None:
        self.input_guards = input_guards or []
        self.output_guards = output_guards or []

    @staticmethod
    def _run(guards: list[Guard], text: str, context: dict[str, Any] | None) -> GuardOutcome:
        results, action = [], "allow"
        severity = {"allow": 0, "redact": 1, "escalate": 2, "block": 3}
        for g in guards:
            r = g.check(text, context)
            results.append(r)
            if r.text is not None:
                text = r.text
            if severity[r.action] > severity[action]:
                action = r.action
        return GuardOutcome(action in ("allow", "redact"), text, action, results)  # type: ignore[arg-type]

    def check_input(self, text: str, context: dict[str, Any] | None = None) -> GuardOutcome:
        return self._run(self.input_guards, text, context)

    def check_output(self, text: str, context: dict[str, Any] | None = None) -> GuardOutcome:
        return self._run(self.output_guards, text, context)
