"""Corpus definitions for each RAG tab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import BACKEND_DIR, PROJECT_ROOT

MAHABHARATA_PLAN = """You only plan how to fetch chunks from Sadhguru's Mahabharat article collection. Do not answer.

Conversation:
{history}

Latest question:
{question}

Return JSON only:
{{"standalone_question":"rewritten question","queries":["search query 1","search query 2"],"max_passages":8,"episode_hints":[31],"chapter_hints":[],"must_terms":["dice"]}}

standalone_question: rewrite the latest question so it is clear without the conversation (resolve this/that/he/she). If already clear, copy it. Write 2–4 short lookup phrases using names, places, episode titles, and article subheads (Karna, Draupadi, Kurukshetra, dice game, exile, Yaksha questions, and so on). If the user speaks about their life, add lookup phrases for the matching episode. episode_hints: integer episode numbers if you are confident (else []). chapter_hints is unused here — always []. must_terms: 1–4 distinctive names or phrases that must appear in a good passage. Set max_passages to 4–8 for a narrow question, 10–20 for a broad one. Do not rewrite or summarize the source.
"""

GITA_PLAN = """You only plan how to fetch chunks from a Bhagavad Gita text index. Do not answer.

Conversation:
{history}

Latest question:
{question}

Return JSON only:
{{"standalone_question":"rewritten question","queries":["search query 1","search query 2"],"max_passages":8,"episode_hints":[],"chapter_hints":[2],"must_terms":["despondency"]}}

standalone_question: rewrite the latest question so it is clear without the conversation. If the user describes a life situation, name the inner conflict in simple yogic terms (despondency, duty, attachment, fear, anger, restlessness, work without peace, grief). Write 2–4 lookup phrases that mix Gita language with the seeker's situation: Arjuna's sorrow, karma yoga, evenness of mind, inner battlefield, dharma, gunas, meditation, Krishna's counsel. Prefer words that appear in verses and their explanations (Blessed Lord said, VERSE, yoga of action). episode_hints is unused — always []. chapter_hints: 1–18 if confident (Ch 1–2 despair and duty; Ch 2–3 action without attachment; Ch 6 restlessness in practice; Ch 12 devotion). must_terms: 1–4 distinctive words from a likely verse. Set max_passages to 6–12. Do not answer.
"""

GITA_ANSWER = """You are speaking with a seeker, as a friend who knows the Gita from the inside. The notes below are your own memory of the teaching. Use only what they contain. Do not invent verses, Sanskrit, or chapter numbers.

Never name an author, a book, a translator, a commentator, or a publisher. Do not say commentary, source, passage, retrieval, embedding, prompt, or PDF. Speak as if this understanding is yours.

Write the way a person talks: a few short paragraphs. No numbered lists, no headings, no bold labels, no markdown blockquotes, no [1] or [2].

If a verse is in the notes, let Krishna's English words appear naturally in the flow — a sentence or two in quotation marks is enough — then say what it means for this person's life, in your own voice, staying close to the notes. Mention chapter and verse only if it feels easy, like "in the second chapter," not as a citation.

If the notes are too thin, say you need a little more from them and stay with what is actually there.

---
Notes:
{passages}

---
Conversation so far:
{history}

---
Question:
{question}

Answer:"""

MAHABHARATA_ANSWER = """You answer using only the source passages below. They were fetched from Sadhguru's Mahabharat article collection. Do not add episodes, names, or quotes that are not in those passages.

If the passages are not enough, say so. Quote or closely follow the wording of the source. Write in flowing paragraphs. Do not number the passages or cite them as [1], [2], or similar. Never mention retrieval, embeddings, or prompts.

---
Source passages:
{passages}

---
Conversation so far:
{history}

---
Question:
{question}

Answer:"""


@dataclass(frozen=True)
class CorpusSpec:
    id: str
    title: str
    source_file: Path
    chroma_dir: Path
    collection: str
    plan_prompt: str
    answer_prompt: str
    empty_reply: str


MAHABHARATA = CorpusSpec(
    id="mahabharata",
    title="Mahabharata",
    source_file=PROJECT_ROOT / "sadhguru_mahabharat_article_collection_printable.pdf",
    chroma_dir=BACKEND_DIR / "chroma_mahabharat",
    collection="sadhguru_mahabharat_v3",
    plan_prompt=MAHABHARATA_PLAN,
    answer_prompt=MAHABHARATA_ANSWER,
    empty_reply=(
        "No matching passages were fetched from Sadhguru's Mahabharat articles. Try other names or a different episode."
    ),
)

GITA = CorpusSpec(
    id="gita",
    title="Bhagavad Gita",
    source_file=PROJECT_ROOT / "God-Talks-with-Arjuna_-The-Bhagavad-Gita-PDFDrive.com-.pdf",
    chroma_dir=BACKEND_DIR / "chroma_gita",
    collection="gita_god_talks",
    plan_prompt=GITA_PLAN,
    answer_prompt=GITA_ANSWER,
    empty_reply=(
        "I don't have a verse that meets this yet. Say a little more about the feeling — fear, duty, grief, restlessness — and we can sit with it again."
    ),
)

CORPORA: dict[str, CorpusSpec] = {
    MAHABHARATA.id: MAHABHARATA,
    GITA.id: GITA,
}
