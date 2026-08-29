"""Local sentence-transformer embeddings (BGE by default)."""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings

_BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


def encode_options(model_name: str) -> tuple[dict, dict]:
    encode_kwargs = {"normalize_embeddings": True}
    query_encode_kwargs = {"normalize_embeddings": True}
    if "bge" in model_name.lower():
        query_encode_kwargs["prompt"] = _BGE_QUERY_PROMPT
    return encode_kwargs, query_encode_kwargs


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    encode_kwargs, query_encode_kwargs = encode_options(settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_encode_kwargs,
    )
