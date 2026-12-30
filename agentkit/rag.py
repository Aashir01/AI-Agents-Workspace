"""Retrieval-augmented generation.

Pipeline: load -> chunk (heading-aware, overlapping) -> contextualise -> index
(hybrid: BM25 lexical + dense vectors) -> retrieve with reciprocal-rank fusion ->
optional LLM rerank -> cite.

Contextual retrieval: each chunk is prefixed with a short header describing where it
sits in its document (doc title + section; with Claude, an LLM-written situating
sentence). This markedly improves recall on chunks that don't repeat the topic.

The default dense embedder is a dependency-free hashed TF-IDF projection so the
whole stack runs offline; swap in any embedding API by implementing ``Embedder``.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol

import numpy as np
from pydantic import BaseModel

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a an the of to in on for and or is are was were be been it this that with as by at from
your you we our us they i me my do does can will what which who when where how""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def _stem(t: str) -> str:
    """Light suffix stripping so 'dogs'/'dog', 'boxes'/'box', 'booking'/'book' match."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith(("ing", "ed")):
        return t[: -3 if t.endswith("ing") else -2]
    if len(t) > 4 and t.endswith(("sses", "xes", "zes", "ches", "shes")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def terms(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text)]


# Offline query expansion (a cheap stand-in for LLM multi-query / HyDE rewriting).
SYNONYMS: dict[str, list[str]] = {
    "money back": ["refund"], "reimburse": ["refund"], "return": ["refund", "return"],
    "cost": ["price", "fee"], "price": ["cost", "fee"], "fee": ["price", "cost"], "charge": ["fee", "price"],
    "book": ["appointment", "schedule"], "appointment": ["booking", "schedule"], "schedule": ["appointment"],
    "cancel": ["cancellation"], "reschedule": ["cancellation", "appointment"],
    "open": ["hours"], "opening": ["hours"], "close": ["hours"], "when": ["hours"],
    "ship": ["shipping", "delivery"], "deliver": ["shipping", "delivery"], "arrive": ["delivery", "shipping"],
    "insurance": ["insurance", "coverage"], "pay": ["payment"], "parking": ["parking", "park"],
    "rent": ["rental", "lease"], "player": ["vendors", "competitors", "companies"],
    "competit": ["competitors", "vendors", "platforms"], "founder": ["founded"], "market size": ["billion", "estimate"],
    "risk": ["risks", "regulation"], "growth": ["growing", "percent"], "launch": ["launched", "announced", "expanded"], "deposit": ["deposit", "security"], "pet": ["pets", "animal"],
}


def expand_query(query: str) -> str:
    q = query.lower()
    extra = [w for k, ws in SYNONYMS.items() if re.search(rf"\b{re.escape(k)}", q) for w in ws]
    return query + (" " + " ".join(extra) if extra else "")


@dataclass
class Document:
    id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str = ""
    section: str = ""
    context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text

    def citation(self) -> str:
        return f"{self.title or self.doc_id}" + (f" § {self.section}" if self.section else "")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None


# --------------------------------------------------------------------- loading
def load_documents(folder: str | Path, exts: Iterable[str] = (".md", ".txt", ".pdf")) -> list[Document]:
    docs = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in exts or not p.is_file():
            continue
        text = read_text(p)
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), p.stem)
        docs.append(Document(id=p.stem, text=text, title=title, metadata={"path": str(p)}))
    return docs


def read_text(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="replace")


# -------------------------------------------------------------------- chunking
def chunk_document(doc: Document, max_words: int = 160, overlap: int = 30) -> list[Chunk]:
    """Split on markdown headings, then into overlapping word windows."""
    sections: list[tuple[str, str]] = []
    current, buf = "", []
    for line in doc.text.splitlines():
        src = re.match(r"^Source:\s*(\S+)\s*$", line)
        if src:  # provenance line -> metadata, not content
            doc.metadata.setdefault("source_url", src.group(1))
            continue
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if buf:
                sections.append((current, "\n".join(buf)))
            current, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if buf:
        sections.append((current, "\n".join(buf)))

    chunks: list[Chunk] = []
    for sec, body in sections:
        words = body.split()
        if not words:
            continue
        step = max(1, max_words - overlap)
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + max_words])
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, doc.title, sec,
                                context=f"From '{doc.title}'" + (f", section '{sec}'." if sec else "."),
                                metadata=dict(doc.metadata)))
            if start + max_words >= len(words):
                break
    return chunks


def contextualize_with_llm(chunks: list[Chunk], docs: dict[str, Document], llm: Any) -> None:
    """Anthropic-style contextual retrieval: an LLM writes a one-line situating context per chunk."""
    for c in chunks:
        doc = docs[c.doc_id]
        resp = llm.complete(
            system="You write one short sentence situating a chunk within its document, to improve search retrieval. Answer with only the sentence.",
            messages=[{"role": "user", "content": f"<document>\n{doc.text[:20000]}\n</document>\n<chunk>\n{c.text}\n</chunk>"}],
            max_tokens=200, effort="low",
        )
        if resp.text:
            c.context = f"{c.context} {resp.text.strip()}"


# ------------------------------------------------------------------- embedders
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of unigrams + bigrams, sublinear tf, L2-normalised."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        ts = terms(text)
        return ts + [f"{a}_{b}" for a, b in zip(ts, ts[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f, n in Counter(self._features(t)).items():
                h = _fnv(f)
                out[i, h % self.dim] += (1 if (h >> 31) & 1 else -1) * (1 + math.log(n))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


def _fnv(s: str) -> int:
    h = 2166136261
    for b in s.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


# ------------------------------------------------------------------------ BM25
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            for q in query:
                if q not in d:
                    continue
                tf = d[q]
                s += self.idf[q] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1)))
            out[i] = s
        return out


# ----------------------------------------------------------------------- index
class RerankScores(BaseModel):
    scores: list[float]


class VectorIndex:
    """Hybrid lexical + dense index with reciprocal-rank fusion."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.chunks: list[Chunk] = []
        self._vecs: np.ndarray | None = None
        self._bm25: BM25 | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._rebuild()

    def _rebuild(self) -> None:
        texts = [c.indexed_text for c in self.chunks]
        self._vecs = self.embedder.embed(texts) if texts else None
        self._bm25 = BM25([terms(t) for t in texts]) if texts else None

    def search(self, query: str, k: int = 4, rrf_k: int = 60, min_score: float = 0.0,
               where: dict[str, Any] | None = None, expand: bool = True) -> list[Hit]:
        if not self.chunks or self._vecs is None or self._bm25 is None:
            return []
        if expand:
            query = expand_query(query)
        lex = self._bm25.scores(terms(query))
        dense = self._vecs @ self.embedder.embed([query])[0]
        lex_rank = {int(i): r for r, i in enumerate(np.argsort(-lex)) if lex[i] > 0}
        dense_rank = {int(i): r for r, i in enumerate(np.argsort(-dense)) if dense[i] > 0}
        fused: dict[int, float] = {}
        for ranks in (lex_rank, dense_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
        hits = []
        for i, s in sorted(fused.items(), key=lambda kv: -kv[1]):
            c = self.chunks[i]
            if where and any(c.metadata.get(key) != v for key, v in where.items()):
                continue
            # Normalise to ~[0,1]: 1.0 means rank-1 in both retrievers.
            norm = s / (2.0 / (rrf_k + 1))
            if norm < min_score:
                continue
            hits.append(Hit(c, round(norm, 4), lex_rank.get(i), dense_rank.get(i)))
            if len(hits) >= k:
                break
        return hits

    def rerank(self, query: str, hits: list[Hit], llm: Any) -> list[Hit]:
        """LLM relevance reranking (cross-encoder style) for higher precision."""
        if not hits:
            return hits
        listing = "\n\n".join(f"[{i}] {h.chunk.text[:800]}" for i, h in enumerate(hits))
        r: RerankScores = llm.structured(
            system="Score each passage's relevance to the query from 0 to 1. Return one score per passage, in order.",
            messages=[{"role": "user", "content": f"Query: {query}\n\nPassages:\n{listing}"}],
            schema=RerankScores, effort="low",
        )
        for h, s in zip(hits, r.scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: -h.score)

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> "VectorIndex":
        idx = cls(embedder)
        idx.add([Chunk(**c) for c in json.loads(Path(path).read_text())])
        return idx


class KnowledgeBase:
    """Convenience wrapper: build from a folder and format retrieved context with citations."""

    def __init__(self, index: VectorIndex | None = None) -> None:
        self.index = index if index is not None else VectorIndex()  # an empty index is falsy (len 0)
        self.documents: dict[str, Document] = {}

    @classmethod
    def from_folder(cls, folder: str | Path, llm: Any | None = None, **chunk_kw: Any) -> "KnowledgeBase":
        kb = cls()
        kb.add_documents(load_documents(folder), llm=llm, **chunk_kw)
        return kb

    def add_documents(self, docs: list[Document], llm: Any | None = None, **chunk_kw: Any) -> None:
        chunks = []
        for d in docs:
            self.documents[d.id] = d
            chunks += chunk_document(d, **chunk_kw)
        if llm is not None:
            contextualize_with_llm(chunks, self.documents, llm)
        self.index.add(chunks)

    def search(self, query: str, k: int = 4, **kw: Any) -> list[Hit]:
        return self.index.search(query, k=k, **kw)

    @staticmethod
    def format_hits(hits: list[Hit]) -> str:
        if not hits:
            return "No relevant passages found in the knowledge base."
        return "\n\n".join(f"[{i + 1}] (source: {h.chunk.citation()}; relevance {h.score:.2f})\n{h.chunk.text}"
                           for i, h in enumerate(hits))


def extractive_answer(query: str, hits: list[Hit], max_sentences: int = 3) -> list[tuple[str, Chunk]]:
    """Pick the sentences that best answer ``query`` (used by offline policies and as a cheap summariser)."""
    q = set(terms(expand_query(query)))
    scored = []
    for rank, h in enumerate(hits):
        head = set(terms(h.chunk.section))
        for sent in re.split(r"(?<=[.!?])\s+", h.chunk.text.strip()):
            st = set(terms(sent))
            score = len(q & st) + 1.5 * len(q & head) - 0.3 * rank
            if st:
                scored.append((score, sent, h.chunk))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for score, sent, ch in scored:
        if score <= 0 or sent in seen:
            continue
        seen.add(sent)
        out.append((sent, ch))
        if len(out) >= max_sentences:
            break
    return out
