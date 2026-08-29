"""Cross-encoder rerank of hybrid candidates."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.documents import Document

from app.config import settings
from app.rag.device import torch_device

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _cross_encoder(model_name: str, device: str):
    from sentence_transformers import CrossEncoder

    logger.info("Loading cross-encoder %s on %s ...", model_name, device)
    return CrossEncoder(model_name, device=device)


def rerank_documents(query: str, documents: list[Document], keep: int) -> list[Document]:
    if not documents:
        return []
    keep = max(keep, 1)
    if len(documents) == 1 or not query.strip():
        return documents[:keep]
    try:
        model = _cross_encoder(settings.rerank_model, torch_device())
        pairs = [(query, doc.page_content[:2000]) for doc in documents]
        scores = model.predict(pairs, show_progress_bar=False)
        ordered = sorted(zip(documents, scores, strict=True), key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _score in ordered[:keep]]
    except Exception:
        logger.exception("Cross-encoder rerank failed; using fused rank order")
        return documents[:keep]


def rerank_query_lists(
    queries: list[str],
    ranked_lists: list[list[Document]],
    keep: int,
) -> list[list[Document]]:
    """Rerank each subquery's candidates against that subquery only."""
    return [
        rerank_documents(query, docs, keep=keep)
        for query, docs in zip(queries, ranked_lists, strict=True)
    ]
