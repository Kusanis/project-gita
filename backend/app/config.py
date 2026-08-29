"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
_GITA_PDF_NAME = "God-Talks-with-Arjuna_-The-Bhagavad-Gita-PDFDrive.com-.pdf"

# Local monorepo keeps PDFs in the project root (parent of backend/).
# Hugging Face Spaces keep the PDF next to the app package (Space root == BACKEND_DIR).
PROJECT_ROOT = BACKEND_DIR.parent
_candidates = [
    Path(os.environ["GITA_DATA_DIR"]) if os.environ.get("GITA_DATA_DIR") else None,
    BACKEND_DIR,
    BACKEND_DIR.parent,
    BACKEND_DIR / "data",
    BACKEND_DIR.parent / "data",
]
for _root in _candidates:
    if _root is not None and (_root / _GITA_PDF_NAME).exists():
        PROJECT_ROOT = _root
        break

load_dotenv(BACKEND_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        extra="ignore",
        env_file_encoding="utf-8",
    )

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    retrieval_k: int = 8
    chunk_size: int = 1000
    chunk_overlap: int = 150
    child_chunk_size: int = 800
    child_chunk_overlap: int = 120
    parent_chunk_size: int = 4000
    parent_chunk_overlap: int = 400
    parent_expand_max: int = 3500
    hybrid_dense_k: int = 10
    hybrid_bm25_k: int = 10
    rerank_candidates: int = 30
    max_per_parent: int = 2
    min_per_query: int = 2
    index_version: str = "v6-gita-verses"
    chroma_collection: str = "sadhguru_mahabharat_v3"
    source_file: Path = PROJECT_ROOT / "sadhguru_mahabharat_article_collection_printable.pdf"
    chroma_dir: Path = BACKEND_DIR / "chroma_mahabharat"
    tts_voice: str = "en-GB-RyanNeural"
    tts_rate: str = "-8%"
    tts_pitch: str = "-2Hz"
    memory_turns: int = 12
    per_query_k: int = 10
    fetch_k_min: int = 4
    fetch_k_max: int = 24
    compress_max_chars: int = 1400


settings = Settings()
