"""Lexical search over child chunks: SQLite FTS5 with BM25 ranking, JSON fallback."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def fts_or_query(text: str) -> str:
    tokens = tokenize(text)
    return " OR ".join(f'"{token}"' for token in tokens)


def fts_and_query(text: str) -> str:
    tokens = tokenize(text)
    return " AND ".join(f'"{token}"' for token in tokens)


class BM25Index:
    """Inverted lexical index. Name kept for callers; ranking is FTS5 bm25() when available."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self._conn: sqlite3.Connection | None = None
        self._use_fts = False
        if documents:
            self._use_fts = self._build_fts(documents)
            if not self._use_fts:
                self._build_python_bm25(documents)

    def _build_python_bm25(self, documents: list[Document]) -> None:
        from rank_bm25 import BM25Okapi

        self._tokens = [tokenize(doc.page_content) for doc in documents]
        self._bm25 = BM25Okapi(self._tokens) if documents else None

    def _build_fts(self, documents: list[Document]) -> bool:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            conn.execute("CREATE VIRTUAL TABLE fts USING fts5(text, tokenize='unicode61')")
            conn.executemany(
                "INSERT INTO fts(rowid, text) VALUES (?, ?)",
                [(index, doc.page_content) for index, doc in enumerate(documents)],
            )
            conn.commit()
        except sqlite3.OperationalError:
            logger.warning("SQLite FTS5 is unavailable; using rank_bm25")
            conn.close()
            return False
        self._conn = conn
        return True

    def search(self, query: str, k: int = 10, must_terms: list[str] | None = None) -> list[Document]:
        if not query.strip() or k < 1 or not self.documents:
            return []
        if self._use_fts and self._conn is not None:
            return self._search_fts(query, k, must_terms)
        return self._search_python(query, k, must_terms)

    def _search_fts(self, query: str, k: int, must_terms: list[str] | None) -> list[Document]:
        assert self._conn is not None
        match = fts_or_query(query)
        if not match:
            return []
        scored: dict[int, float] = {}
        self._accumulate_fts(match, scored, fetch=max(k * 4, k))
        if must_terms:
            for term in must_terms:
                extra = fts_and_query(term)
                if extra:
                    self._accumulate_fts(extra, scored, fetch=k, bonus=1.5)
        ordered = sorted(scored, key=scored.get, reverse=True)
        hits: list[Document] = []
        for index in ordered[:k]:
            if scored[index] >= 0:
                hits.append(self.documents[index])
        return hits

    def _accumulate_fts(self, match: str, scored: dict[int, float], fetch: int, bonus: float = 0.0) -> None:
        assert self._conn is not None
        try:
            rows = self._conn.execute(
                "SELECT rowid, bm25(fts) AS rank FROM fts WHERE fts MATCH ? ORDER BY rank LIMIT ?",
                (match, fetch),
            ).fetchall()
        except sqlite3.OperationalError:
            logger.exception("FTS query failed for %r", match)
            return
        for rowid, rank in rows:
            # bm25() is lower-is-better (more negative = better). Flip to a positive score.
            score = bonus + (-float(rank if rank is not None else 0.0))
            scored[int(rowid)] = scored.get(int(rowid), 0.0) + score

    def _search_python(self, query: str, k: int, must_terms: list[str] | None) -> list[Document]:
        if not getattr(self, "_bm25", None):
            return []
        scores = self._bm25.get_scores(tokenize(query))
        if must_terms:
            lowered = [term.lower() for term in must_terms if term.strip()]
            for index, doc in enumerate(self.documents):
                body = doc.page_content.lower()
                hits = sum(1 for term in lowered if term in body)
                if hits:
                    scores[index] += 0.75 * hits
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[Document] = []
        for index in ranked[:k]:
            if scores[index] <= 0:
                break
            hits.append(self.documents[index])
        return hits

    def dump(self, path: Path) -> None:
        payload = {
            "texts": [doc.page_content for doc in self.documents],
            "metadatas": [doc.metadata for doc in self.documents],
        }
        if path.suffix == ".json":
            path.write_text(json.dumps(payload), encoding="utf-8")
            return
        dest = sqlite3.connect(str(path))
        try:
            dest.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, text TEXT, metadata TEXT)")
            dest.executemany(
                "INSERT INTO docs(id, text, metadata) VALUES (?, ?, ?)",
                [
                    (index, doc.page_content, json.dumps(doc.metadata))
                    for index, doc in enumerate(self.documents)
                ],
            )
            dest.commit()
        finally:
            dest.close()

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            docs = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(data["texts"], data["metadatas"], strict=True)
            ]
            return cls(docs)
        source = sqlite3.connect(str(path))
        try:
            rows = source.execute("SELECT id, text, metadata FROM docs ORDER BY id").fetchall()
        finally:
            source.close()
        docs = [
            Document(page_content=text, metadata=json.loads(meta))
            for _id, text, meta in rows
        ]
        return cls(docs)
