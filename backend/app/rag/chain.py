"""RAG pipeline: plan fetches, pull source chunks as-is, then answer from those passages."""

from __future__ import annotations

import logging
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.config import settings
from app.rag.corpus import CorpusSpec, MAHABHARATA
from app.rag.retrieve import fetch_chunks, plan_fetch
from app.rag.store import VectorStoreError, build_vector_store
from app.schemas import ChatTurn

logger = logging.getLogger(__name__)


def format_source_passages(docs) -> str:
    parts: list[str] = []
    for doc in docs:
        title = str(doc.metadata.get("article") or "").strip()
        body = doc.page_content.strip()
        try:
            chapter = int(doc.metadata.get("chapter"))
        except (TypeError, ValueError):
            chapter = -1
        try:
            verse = int(doc.metadata.get("verse"))
        except (TypeError, ValueError):
            verse = -1
        heading = title
        if chapter > 0 and verse > 0:
            heading = f"Bhagavad Gita {chapter}:{verse}"
        elif chapter > 0 and (not heading or not heading.lower().startswith("chapter")):
            heading = f"Chapter {chapter}" if not heading else f"{heading} (Chapter {chapter})"
        if heading and not body.lower().startswith(heading.lower()[:24]):
            parts.append(f"{heading}\n\n{body}")
        else:
            parts.append(body)
    return "\n\n---\n\n".join(parts)


def format_history(history: list[ChatTurn]) -> str:
    if not history:
        return "(This is the beginning of the conversation.)"
    lines: list[str] = []
    for turn in history[-settings.memory_turns :]:
        speaker = "Seeker" if turn.role == "user" else "Sage"
        lines.append(f"{speaker}: {turn.content.strip()}")
    return "\n\n".join(lines)


class RAGPipeline:
    def __init__(self, spec: CorpusSpec | None = None) -> None:
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Copy backend/.env.example to backend/.env and add your key."
            )

        self.spec = spec or MAHABHARATA
        self.index = build_vector_store(self.spec)
        self.vector_db = self.index.chroma
        self.planner_llm = ChatGroq(
            model=settings.groq_model,
            temperature=0.0,
            groq_api_key=settings.groq_api_key,
        )
        self.answer_llm = ChatGroq(
            model=settings.groq_model,
            temperature=0.2,
            groq_api_key=settings.groq_api_key,
        )
        prompt = ChatPromptTemplate.from_template(self.spec.answer_prompt)
        self.chain = prompt | self.answer_llm | StrOutputParser()

    def ask(self, question: str, history: list[ChatTurn] | None = None) -> tuple[str, list[str]]:
        history = history or []
        started = time.perf_counter()
        plan = plan_fetch(
            self.planner_llm,
            question,
            history,
            plan_prompt=self.spec.plan_prompt,
        )
        planned_at = time.perf_counter()
        try:
            retrieved = fetch_chunks(self.index, plan)
        except Exception as exc:
            logger.exception("Fetch failed for %s", self.spec.id)
            raise VectorStoreError(f"RAG fetch failed: {exc}") from exc
        fetched_at = time.perf_counter()

        if not retrieved:
            logger.info(
                "latency_s corpus=%s plan=%.3f fetch=%.3f generate=0.000 total=%.3f empty=1",
                self.spec.id,
                planned_at - started,
                fetched_at - planned_at,
                fetched_at - started,
            )
            return self.spec.empty_reply, []

        try:
            answer = self.chain.invoke(
                {
                    "passages": format_source_passages(retrieved),
                    "history": format_history(history),
                    "question": question,
                }
            )
        except Exception as exc:
            logger.exception("LLM generation failed for %s", self.spec.id)
            raise RuntimeError(f"The language model failed to generate an answer: {exc}") from exc

        generated_at = time.perf_counter()
        logger.info(
            "latency_s corpus=%s plan=%.3f fetch=%.3f generate=%.3f total=%.3f passages=%s",
            self.spec.id,
            planned_at - started,
            fetched_at - planned_at,
            generated_at - fetched_at,
            generated_at - started,
            len(retrieved),
        )
        return answer, [doc.page_content for doc in retrieved]

    def retrieve(self, question: str, history: list[ChatTurn] | None = None) -> tuple[list, object]:
        """Return expanded passages and the fetch plan (for offline eval)."""
        history = history or []
        plan = plan_fetch(
            self.planner_llm,
            question,
            history,
            plan_prompt=self.spec.plan_prompt,
        )
        return fetch_chunks(self.index, plan), plan
