"""Postgres + pgvector knowledge store, and a production embedding model.

``PgVectorIndex`` is a drop-in replacement for the in-memory ``VectorIndex``: the same
``add``/``search`` interface and the same hybrid retrieval (dense cosine via an HNSW index
plus Postgres full-text search, merged with reciprocal-rank fusion), but persistent,
shared between processes and partitioned by ``namespace`` so every tenant's documents
are isolated.

    DATABASE_URL=postgresql://agent:agent@localhost:5432/agents
    EMBEDDINGS=voyage VOYAGE_API_KEY=...      # optional; default is the offline hashing embedder

Requires ``pip install -e ".[postgres]"`` and ``CREATE EXTENSION vector``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .rag import Chunk, Embedder, HashingEmbedder, Hit, KnowledgeBase, expand_query, load_documents, terms


class VoyageEmbedder:
    """Voyage AI embeddings (Anthropic's recommended embedding provider)."""

    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, model: str = "voyage-3.5", api_key: str | None = None, dim: int = 1024,
                 http: httpx.Client | None = None) -> None:
        self.model, self.dim = model, dim
        self.key = api_key or os.environ["VOYAGE_API_KEY"]
        self.http = http or httpx.Client(timeout=60)

    def embed(self, texts: list[str], input_type: str = "document") -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            r = self.http.post(self.URL, headers={"Authorization": f"Bearer {self.key}"},
                               json={"input": texts[i:i + 128], "model": self.model, "input_type": input_type,
                                     "output_dimension": self.dim})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        v = np.array(out, dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text], input_type="query")[0]


def embedder_from_env() -> Embedder:
    if os.getenv("EMBEDDINGS", "").lower() == "voyage":
        return VoyageEmbedder(os.getenv("VOYAGE_MODEL", "voyage-3.5"))
    return HashingEmbedder()


def _vec(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v.tolist()) + "]"


class PgVectorIndex:
    def __init__(self, dsn: str | None = None, namespace: str = "default", embedder: Embedder | None = None,
                 table: str = "kb_chunks") -> None:
        import psycopg

        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError("invalid table name")
        self.dsn = dsn or os.environ["DATABASE_URL"]
        self.namespace, self.table = namespace, table
        self.embedder = embedder or embedder_from_env()
        self.dim = int(getattr(self.embedder, "dim", 1024))
        self.conn = psycopg.connect(self.dsn, autocommit=True)
        self._schema()

    def _schema(self) -> None:
        t = self.table
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"""CREATE TABLE IF NOT EXISTS {t} (
                namespace TEXT NOT NULL, id TEXT NOT NULL, doc_id TEXT, title TEXT, section TEXT, context TEXT,
                text TEXT NOT NULL, metadata JSONB DEFAULT '{{}}', embedding vector({self.dim}),
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' ||
                    coalesce(section,'') || ' ' || coalesce(context,'') || ' ' || text)) STORED,
                PRIMARY KEY (namespace, id))""")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw (embedding vector_cosine_ops)")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {t}_tsv ON {t} USING gin (tsv)")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {t}_ns ON {t} (namespace)")
            cur.execute("CREATE TABLE IF NOT EXISTS kb_meta (namespace TEXT, table_name TEXT, fingerprint TEXT, "
                        "PRIMARY KEY (namespace, table_name))")

    def __len__(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table} WHERE namespace=%s", (self.namespace,))
            return int(cur.fetchone()[0])

    def clear(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE namespace=%s", (self.namespace,))

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.indexed_text for c in chunks])
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.table} (namespace,id,doc_id,title,section,context,text,metadata,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
                    ON CONFLICT (namespace,id) DO UPDATE SET text=EXCLUDED.text, context=EXCLUDED.context,
                    title=EXCLUDED.title, section=EXCLUDED.section, metadata=EXCLUDED.metadata,
                    embedding=EXCLUDED.embedding""",
                [(self.namespace, c.id, c.doc_id, c.title, c.section, c.context, c.text,
                  json.dumps(c.metadata, default=str), _vec(v)) for c, v in zip(chunks, vecs)])

    def search(self, query: str, k: int = 4, rrf_k: int = 60, min_score: float = 0.0,
               where: dict[str, Any] | None = None, expand: bool = True, pool: int = 40) -> list[Hit]:
        if expand:
            query = expand_query(query)
        words = sorted({re.sub(r"[^a-z0-9]", "", w) for w in terms(query)} - {""})
        embed_query = getattr(self.embedder, "embed_query", None)
        qvec = embed_query(query) if embed_query else self.embedder.embed([query])[0]
        filt, args = "", []
        for key, val in (where or {}).items():
            filt += " AND metadata->>%s = %s"
            args += [key, str(val)]
        cols = "id, doc_id, title, section, context, text, metadata"
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT {cols} FROM {self.table} WHERE namespace=%s{filt} "
                        f"ORDER BY embedding <=> %s::vector LIMIT %s", [self.namespace, *args, _vec(qvec), pool])
            dense = cur.fetchall()
            lex = []
            if words:
                tsq = " | ".join(f"{w}:*" for w in words)
                cur.execute(f"SELECT {cols} FROM {self.table}, to_tsquery('english', %s) q WHERE namespace=%s{filt} "
                            f"AND tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s", [tsq, self.namespace, *args, pool])
                lex = cur.fetchall()
        rows: dict[str, tuple] = {}
        fused: dict[str, float] = {}
        lex_rank, dense_rank = {r[0]: i for i, r in enumerate(lex)}, {r[0]: i for i, r in enumerate(dense)}
        for ranks, res in ((lex_rank, lex), (dense_rank, dense)):
            for r in res:
                rows[r[0]] = r
                fused[r[0]] = fused.get(r[0], 0.0) + 1.0 / (rrf_k + ranks[r[0]] + 1)
        hits = []
        for cid, s in sorted(fused.items(), key=lambda kv: -kv[1])[:k]:
            r = rows[cid]
            norm = s / (2.0 / (rrf_k + 1))
            if norm < min_score:
                continue
            meta = r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}")
            hits.append(Hit(Chunk(r[0], r[1], r[5], r[2] or "", r[3] or "", r[4] or "", meta), round(norm, 4),
                            lex_rank.get(cid), dense_rank.get(cid)))
        return hits

    # ------------------------------------------------------------ sync from a folder
    def fingerprint(self) -> str | None:
        with self.conn.cursor() as cur:
            cur.execute("SELECT fingerprint FROM kb_meta WHERE namespace=%s AND table_name=%s",
                        (self.namespace, self.table))
            row = cur.fetchone()
            return row[0] if row else None

    def set_fingerprint(self, fp: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute("INSERT INTO kb_meta VALUES (%s,%s,%s) ON CONFLICT (namespace, table_name) "
                        "DO UPDATE SET fingerprint=EXCLUDED.fingerprint", (self.namespace, self.table, fp))


def folder_fingerprint(folder: str | Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def knowledge_base(folder: str | Path, namespace: str = "default", llm: Any | None = None) -> KnowledgeBase:
    """In-memory KB, or a pgvector-backed one when ``DATABASE_URL`` is set (re-indexed only when files change)."""
    if not os.getenv("DATABASE_URL"):
        return KnowledgeBase.from_folder(folder, llm=llm)
    index = PgVectorIndex(namespace=namespace)
    kb = KnowledgeBase(index)  # type: ignore[arg-type]
    fp = folder_fingerprint(folder)
    if index.fingerprint() != fp or len(index) == 0:
        index.clear()
        kb.add_documents(load_documents(folder), llm=llm)
        index.set_fingerprint(fp)
    else:
        kb.documents = {d.id: d for d in load_documents(folder)}
    return kb
