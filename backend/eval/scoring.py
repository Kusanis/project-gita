"""Hit/miss rules and RAGAS-style lexical groundedness scores."""

from __future__ import annotations

from app.rag.bm25 import tokenize
from app.rag.compress import split_sentences


def metadata_ints(docs, key: str) -> list[int]:
    values: set[int] = set()
    for doc in docs:
        raw = doc.metadata.get(key) if hasattr(doc, "metadata") else None
        if raw in (None, -1, "-1", 0, "0"):
            continue
        try:
            values.add(int(raw))
        except (TypeError, ValueError):
            continue
    return sorted(values)


def axis_hit(expected: list[int], got: list[int], require_all: bool) -> bool | None:
    if not expected:
        return None
    got_set = set(got)
    if require_all:
        return all(item in got_set for item in expected)
    return any(item in got_set for item in expected)


def judge_row(row: dict, docs) -> tuple[bool, bool, dict]:
    """Return (judged, ok, detail). Multi-part rows must cover every expected id."""
    require_all = str(row.get("slice") or "") == "multi-part"
    got_episodes = metadata_ints(docs, "episode")
    got_chapters = metadata_ints(docs, "chapter")
    episode_ok = axis_hit(list(row.get("expected_episodes") or []), got_episodes, require_all)
    chapter_ok = axis_hit(list(row.get("expected_chapters") or []), got_chapters, require_all)
    judged = episode_ok is not None or chapter_ok is not None
    ok = True
    if episode_ok is not None:
        ok = ok and episode_ok
    if chapter_ok is not None:
        ok = ok and chapter_ok
    detail = {
        "got_episodes": got_episodes,
        "got_chapters": got_chapters,
        "episode_ok": episode_ok,
        "chapter_ok": chapter_ok,
        "require_all": require_all,
    }
    return judged, ok, detail


def token_coverage(needle: str, haystack: str) -> float:
    left = set(tokenize(needle))
    right = set(tokenize(haystack))
    if not left:
        return 1.0
    return len(left & right) / len(left)


def faithfulness_score(answer: str, contexts: list[str], threshold: float = 0.4) -> float:
    """Share of answer sentences whose tokens are mostly present in retrieved context."""
    blob = "\n".join(contexts)
    sentences = [sent for sent in split_sentences(answer) if len(tokenize(sent)) >= 4]
    if not sentences:
        return 1.0 if not answer.strip() else token_coverage(answer, blob)
    hits = [token_coverage(sent, blob) for sent in sentences]
    return sum(1.0 if value >= threshold else value for value in hits) / len(hits)


def context_precision_score(question: str, contexts: list[str]) -> float:
    """Share of retrieved passages that overlap the question (lexical context precision)."""
    if not contexts:
        return 0.0
    scores = []
    for context in contexts:
        overlap = max(token_coverage(question, context), token_coverage(context[:400], question))
        scores.append(1.0 if overlap >= 0.12 else overlap)
    return sum(scores) / len(scores)


def answer_relevancy_score(question: str, answer: str) -> float:
    return token_coverage(question, answer)
