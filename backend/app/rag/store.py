"""Chroma + BM25 corpus index; rebuild when the source fingerprint changes."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from tqdm.auto import tqdm

from app.rag.bm25 import BM25Index
from app.rag.corpus import CorpusSpec, MAHABHARATA
from app.rag.embeddings import get_embeddings
from app.rag.ingest import load_corpus_bundle, source_fingerprint
from app.rag.retrieve import CorpusIndex

logger = logging.getLogger(__name__)

BATCH_SIZE = 256


class VectorStoreError(RuntimeError):
    """Raised when indexing or retrieval against Chroma fails."""


def _collection_count(store: Chroma) -> int:
    try:
        return store._collection.count()  # noqa: SLF001 — Chroma client API
    except Exception:
        return 0


def _sidecar_paths(chroma_dir: Path, collection: str) -> tuple[Path, Path, Path, Path]:
    return (
        chroma_dir / f"{collection}.meta.json",
        chroma_dir / f"{collection}.fts.sqlite",
        chroma_dir / f"{collection}.bm25.json",
        chroma_dir / f"{collection}.parents.json",
    )


def _write_sidecars(
    chroma_dir: Path,
    collection: str,
    fingerprint: str,
    bm25: BM25Index,
    parents: dict[str, dict],
) -> None:
    meta_path, fts_path, _legacy_json, parents_path = _sidecar_paths(chroma_dir, collection)
    meta_path.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
    if fts_path.exists():
        fts_path.unlink()
    bm25.dump(fts_path)
    parents_path.write_text(json.dumps(parents), encoding="utf-8")


def _load_sidecars(chroma_dir: Path, collection: str) -> tuple[BM25Index, dict[str, dict]] | None:
    _meta_path, fts_path, legacy_json, parents_path = _sidecar_paths(chroma_dir, collection)
    if not parents_path.exists():
        return None
    lexical_path = fts_path if fts_path.exists() else legacy_json
    if not lexical_path.exists():
        return None
    try:
        bm25 = BM25Index.load(lexical_path)
        parents = json.loads(parents_path.read_text(encoding="utf-8"))
        return bm25, parents
    except Exception:
        logger.exception("Failed to load retrieval sidecars for %s", collection)
        return None


def _index_documents(store: Chroma, chunks: list[Document], label: str) -> None:
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"Indexing {label}"):
        batch = chunks[i : i + BATCH_SIZE]
        ids = [f"{label}-{i + offset}" for offset, _doc in enumerate(batch)]
        store.add_documents(batch, ids=ids)


def build_vector_store(spec: CorpusSpec | None = None) -> CorpusIndex:
    """Open a fingerprinted Chroma collection and matching BM25/parent sidecars."""
    spec = spec or MAHABHARATA
    chroma_dir: Path = spec.chroma_dir
    chroma_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint(spec.source_file)
    collection = f"{spec.collection}_{fingerprint}"
    meta_path, _fts_path, _legacy_json, _parents_path = _sidecar_paths(chroma_dir, collection)

    try:
        store = Chroma(
            collection_name=collection,
            embedding_function=get_embeddings(),
            persist_directory=str(chroma_dir),
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to open Chroma vector store for {spec.title}: {exc}") from exc

    sidecars = _load_sidecars(chroma_dir, collection)
    recorded = None
    if meta_path.exists():
        try:
            recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint")
        except json.JSONDecodeError:
            recorded = None

    if _collection_count(store) > 0 and sidecars and recorded == fingerprint:
        bm25, parents = sidecars
        logger.info(
            "Loaded existing %s collection %s (%s vectors).",
            spec.title,
            collection,
            _collection_count(store),
        )
        return CorpusIndex(chroma=store, bm25=bm25, parents=parents, spec=spec)

    logger.info("Indexing %s from %s (fingerprint %s) ...", spec.title, spec.source_file.name, fingerprint)
    try:
        if _collection_count(store) > 0:
            logger.warning("Clearing incomplete %s collection %s before reindex.", spec.title, collection)
            store.delete_collection()
            store = Chroma(
                collection_name=collection,
                embedding_function=get_embeddings(),
                persist_directory=str(chroma_dir),
            )
        children, parents = load_corpus_bundle(spec.source_file)
        bm25 = BM25Index(children)
        _index_documents(store, children, spec.id)
        _write_sidecars(chroma_dir, collection, fingerprint, bm25, parents)
    except Exception as exc:
        raise VectorStoreError(f"Failed to index {spec.title}: {exc}") from exc

    logger.info("Indexing complete for %s (%s chunks).", spec.title, _collection_count(store))
    return CorpusIndex(chroma=store, bm25=bm25, parents=parents, spec=spec)
