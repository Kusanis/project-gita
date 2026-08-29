"""Extractive compression of expanded parent passages."""

from __future__ import annotations

import re

from langchain_core.documents import Document

from app.config import settings
from app.rag.bm25 import tokenize

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def compress_text(
    text: str,
    query: str,
    must_terms: list[str] | None = None,
    max_chars: int | None = None,
    keep_lead: int = 1,
) -> str:
    """Keep query-overlapping sentences plus neighbors. Leave short texts untouched."""
    limit = max_chars if max_chars is not None else settings.compress_max_chars
    stripped = text.strip()
    if not stripped or len(stripped) <= limit:
        return stripped
    terms = set(tokenize(query))
    for term in must_terms or []:
        terms.update(tokenize(term))
    sentences = split_sentences(stripped)
    if not sentences:
        return stripped[:limit]
    keep: set[int] = {len(sentences) - 1}
    keep.update(range(min(max(keep_lead, 1), len(sentences))))
    if terms:
        for index, sentence in enumerate(sentences):
            if set(tokenize(sentence)) & terms:
                keep.update({index - 1, index, index + 1})
    ordered = [sentences[i] for i in sorted(keep) if 0 <= i < len(sentences)]
    packed = " ".join(ordered)
    if len(packed) < limit * 0.35:
        packed = stripped[:limit]
    if len(packed) > limit:
        packed = packed[:limit].rsplit(" ", 1)[0]
    return packed.strip() or stripped[:limit]


def compress_document(
    doc: Document,
    query: str,
    must_terms: list[str] | None = None,
    max_chars: int | None = None,
) -> Document:
    verse = -1
    try:
        verse = int(doc.metadata.get("verse"))
    except (TypeError, ValueError):
        verse = -1
    lead = 4 if verse > 0 else 1
    limit = max_chars
    if verse > 0 and max_chars is None:
        limit = max(settings.compress_max_chars, 2000)
    compressed = compress_text(doc.page_content, query, must_terms, limit, keep_lead=lead)
    if compressed == doc.page_content:
        return doc
    return Document(page_content=compressed, metadata=doc.metadata)
