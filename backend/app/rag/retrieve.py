"""Plan searches, hybrid-fetch child chunks, rerank, then expand to parents."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.config import settings
from app.rag.compress import compress_document
from app.rag.rerank import rerank_documents, rerank_query_lists
from app.schemas import ChatTurn

logger = logging.getLogger(__name__)

_PRONOUNS = re.compile(
    r"\b(he|she|they|him|her|his|their|this|that|those|it)\b",
    flags=re.IGNORECASE,
)

DEFAULT_PLAN_PROMPT = """You only plan how to fetch chunks from a text index. Do not answer the question.

Conversation:
{history}

Latest question:
{question}

Return JSON only:
{{"standalone_question":"rewritten question","queries":["search query 1","search query 2"],"max_passages":8,"episode_hints":[],"chapter_hints":[],"must_terms":[]}}
"""


@dataclass
class FetchPlan:
    queries: list[str]
    max_passages: int
    episode_hints: list[int] = field(default_factory=list)
    chapter_hints: list[int] = field(default_factory=list)
    must_terms: list[str] = field(default_factory=list)
    standalone_question: str = ""


@dataclass
class CorpusIndex:
    chroma: object
    bm25: object
    parents: dict[str, dict]
    spec: object


def _history_text(history: list[ChatTurn]) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-settings.memory_turns :]:
        speaker = "User" if turn.role == "user" else "Assistant"
        lines.append(f"{speaker}: {turn.content.strip()}")
    return "\n".join(lines)


def rewrite_question(question: str, history: list[ChatTurn] | None) -> str:
    """Make a follow-up usable as a search seed when the planner omits standalone_question."""
    text = question.strip()
    if not text or not history:
        return text
    if not _PRONOUNS.search(text):
        return text
    last_user = next((turn.content.strip() for turn in reversed(history) if turn.role == "user"), "")
    if not last_user or last_user == text:
        return text
    context = last_user[:180]
    return f"{text} (context: {context})"


def _clamp_passages(value: object) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = settings.fetch_k_min
    return max(settings.fetch_k_min, min(settings.fetch_k_max, count))


def _as_int_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    hints: list[int] = []
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in hints:
            hints.append(number)
    return hints[:8]


def _as_term_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    terms: list[str] = []
    for item in value:
        term = str(item).strip()
        if term and term not in terms:
            terms.append(term)
    return terms[:6]


def _parse_plan(raw: str, question: str) -> FetchPlan:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    queries: list[str] = []
    max_passages = settings.fetch_k_min
    episode_hints: list[int] = []
    chapter_hints: list[int] = []
    must_terms: list[str] = []
    standalone = ""
    if match:
        try:
            data = json.loads(match.group(0))
            queries = [
                str(item).strip()
                for item in data.get("queries") or []
                if str(item).strip()
            ]
            if "max_passages" in data:
                max_passages = _clamp_passages(data.get("max_passages"))
            episode_hints = _as_int_list(data.get("episode_hints"))
            chapter_hints = _as_int_list(data.get("chapter_hints"))
            must_terms = _as_term_list(data.get("must_terms"))
            standalone = str(data.get("standalone_question") or "").strip()
        except json.JSONDecodeError:
            queries = []
    seed_source = standalone or question
    unique: list[str] = []
    seed = seed_source.strip() if len(seed_source.strip()) <= 220 else ""
    for item in [seed, *queries]:
        if item and item not in unique:
            unique.append(item)
    if not unique:
        unique = [question.strip() or "Mahabharat"]
    return FetchPlan(
        queries=unique[:5],
        max_passages=max_passages,
        episode_hints=episode_hints,
        chapter_hints=chapter_hints,
        must_terms=must_terms,
        standalone_question=standalone or question.strip(),
    )


def plan_fetch(
    llm: ChatGroq,
    question: str,
    history: list[ChatTurn],
    plan_prompt: str | None = None,
) -> FetchPlan:
    """Use the LLM only to choose search queries. It never sees or edits source text."""
    fallback = rewrite_question(question, history)
    try:
        prompt = plan_prompt or DEFAULT_PLAN_PROMPT
        chain = ChatPromptTemplate.from_template(prompt) | llm | StrOutputParser()
        raw = chain.invoke({"history": _history_text(history), "question": question})
        plan = _parse_plan(raw, fallback)
        if not str(plan.standalone_question).strip():
            plan.standalone_question = fallback
        logger.info(
            "Fetch plan standalone=%r queries=%s max_passages=%s episodes=%s chapters=%s terms=%s",
            plan.standalone_question,
            plan.queries,
            plan.max_passages,
            plan.episode_hints,
            plan.chapter_hints,
            plan.must_terms,
        )
        return plan
    except Exception:
        logger.exception("Fetch planning failed; using the rewritten question")
        return FetchPlan(
            queries=[fallback or question],
            max_passages=settings.fetch_k_min,
            standalone_question=fallback or question,
        )


def _doc_key(doc: Document) -> str:
    parent = str(doc.metadata.get("parent_id") or "")
    chunk = str(doc.metadata.get("chunk_index") or "")
    if parent:
        return f"{parent}:{chunk}:{doc.page_content.strip()[:120]}"
    return doc.page_content.strip()[:400]


def rrf_merge(ranked_lists: list[list[Document]], limit: int) -> list[Document]:
    scores: dict[str, float] = {}
    first_seen: dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            first_seen.setdefault(key, doc)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [first_seen[key] for key in ordered[:limit]]


def reserve_per_query(ranked_lists: list[list[Document]], min_per: int) -> list[Document]:
    """Keep at least min_per unique docs from each per-query ranking."""
    reserved: list[Document] = []
    seen: set[str] = set()
    for ranked in ranked_lists:
        taken = 0
        for doc in ranked:
            key = _doc_key(doc)
            if key in seen:
                continue
            seen.add(key)
            reserved.append(doc)
            taken += 1
            if taken >= min_per:
                break
    return reserved


def merge_unique(head: list[Document], tail: list[Document]) -> list[Document]:
    seen: set[str] = set()
    merged: list[Document] = []
    for doc in [*head, *tail]:
        key = _doc_key(doc)
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
    return merged


def hint_boost_order(documents: list[Document], plan: FetchPlan) -> list[Document]:
    """Lift hinted episodes/chapters and must_term matches without dropping the rest."""
    episodes = set(plan.episode_hints)
    chapters = set(plan.chapter_hints)
    terms = [term.lower() for term in plan.must_terms]

    def sort_key(item: tuple[int, Document]) -> tuple[float, int]:
        index, doc = item
        bonus = 0.0
        try:
            if episodes and int(doc.metadata.get("episode")) in episodes:
                bonus += 2.0
        except (TypeError, ValueError):
            pass
        try:
            if chapters and int(doc.metadata.get("chapter")) in chapters:
                bonus += 2.0
        except (TypeError, ValueError):
            pass
        if terms:
            body = doc.page_content.lower()
            bonus += 0.8 * sum(1 for term in terms if term in body)
        return (-bonus, index)

    return [doc for _key, doc in sorted(enumerate(documents), key=sort_key)]


def cap_per_parent(documents: list[Document], limit: int, max_per: int) -> list[Document]:
    counts: dict[str, int] = {}
    chosen: list[Document] = []
    leftover: list[Document] = []
    for doc in documents:
        parent = str(doc.metadata.get("parent_id") or _doc_key(doc))
        used = counts.get(parent, 0)
        if used >= max_per:
            leftover.append(doc)
            continue
        counts[parent] = used + 1
        chosen.append(doc)
        if len(chosen) >= limit:
            return chosen
    for doc in leftover:
        if len(chosen) >= limit:
            break
        chosen.append(doc)
    return chosen


def expand_to_parent(doc: Document, parents: dict[str, dict]) -> Document:
    parent_id = str(doc.metadata.get("parent_id") or "")
    info = parents.get(parent_id)
    if not info:
        return doc
    parent_text = str(info.get("text") or "")
    if not parent_text:
        return doc
    if len(parent_text) <= settings.parent_expand_max:
        return Document(page_content=parent_text, metadata=doc.metadata)
    body = doc.page_content
    article = str(doc.metadata.get("article") or "")
    if article and body.startswith(article):
        body = body[len(article) :].lstrip()
    needle = body[:96]
    idx = parent_text.find(needle) if needle else -1
    if idx < 0:
        idx = 0
    start = max(0, idx - 400)
    end = min(len(parent_text), idx + max(len(body), 800) + 400)
    window = parent_text[start:end]
    return Document(page_content=window, metadata=doc.metadata)


def _dense_search(chroma, query: str, k: int) -> list[Document]:
    try:
        return chroma.similarity_search(query, k=k)
    except Exception:
        logger.exception("Dense search failed for query %r", query)
        return []


def fetch_chunks(index: CorpusIndex, plan: FetchPlan) -> list[Document]:
    """Hybrid BM25 + dense search, per-query quota, hint boost, rerank, parent expansion."""
    dense_k = max(settings.hybrid_dense_k, 1)
    bm25_k = max(settings.hybrid_bm25_k, 1)
    min_per = max(settings.min_per_query, 1)
    ranked_lists: list[list[Document]] = []
    per_query: list[list[Document]] = []

    for query in plan.queries:
        dense_hits = _dense_search(index.chroma, query, dense_k)
        try:
            bm25_hits = index.bm25.search(query, k=bm25_k, must_terms=plan.must_terms)
        except Exception:
            logger.exception("BM25 search failed for query %r", query)
            bm25_hits = []
        query_lists = [dense_hits, bm25_hits]
        ranked_lists.extend(query_lists)
        per_query.append(rrf_merge(query_lists, dense_k + bm25_k))

    per_keep = max(min_per * 4, dense_k)
    per_query = rerank_query_lists(plan.queries, per_query, keep=per_keep)

    if plan.must_terms:
        try:
            ranked_lists.append(
                index.bm25.search(" ".join(plan.must_terms), k=bm25_k, must_terms=plan.must_terms)
            )
        except Exception:
            logger.exception("BM25 must_terms search failed")

    if not any(ranked_lists):
        return []

    reserved = reserve_per_query(per_query, min_per)
    fused_cap = max(settings.rerank_candidates, plan.max_passages)
    fused = hint_boost_order(merge_unique(reserved, rrf_merge(ranked_lists, fused_cap)), plan)
    rerank_query = plan.standalone_question or plan.queries[0]
    keep = min(fused_cap, max(plan.max_passages * 3, plan.max_passages))
    reranked = rerank_documents(rerank_query, fused, keep=keep)
    ordered = hint_boost_order(merge_unique(reserved, reranked), plan)
    quota_floor = min(settings.fetch_k_max, max(plan.max_passages, min_per * len(plan.queries)))
    capped = cap_per_parent(ordered, quota_floor, settings.max_per_parent)
    expanded = [expand_to_parent(doc, index.parents) for doc in capped]
    focus = plan.standalone_question or " ".join(plan.queries)
    compressed = [compress_document(doc, focus, plan.must_terms) for doc in expanded]
    logger.info(
        "Fetched %s passages (fused=%s queries=%s episodes=%s chapters=%s reserved=%s)",
        len(compressed),
        len(fused),
        len(plan.queries),
        plan.episode_hints,
        plan.chapter_hints,
        len(reserved),
    )
    return compressed
