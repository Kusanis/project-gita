"""FastAPI entrypoint for the Mahabharata and Gita RAG chatbots."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from app.config import settings
from app.rag import CorpusReadError, RAGPipeline, VectorStoreError
from app.rag.corpus import CORPORA
from app.schemas import ChatRequest, ChatResponse, SourceChunk, TtsRequest
from app.tts import synthesize_speech

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pipelines: dict[str, RAGPipeline] = {}
startup_errors: dict[str, str] = {}
_lock = threading.Lock()


def ensure_pipeline(corpus_id: str) -> RAGPipeline:
    if corpus_id not in CORPORA:
        raise HTTPException(status_code=400, detail=f"Unknown corpus '{corpus_id}'.")
    if corpus_id in pipelines:
        return pipelines[corpus_id]
    if corpus_id in startup_errors:
        raise HTTPException(status_code=503, detail=startup_errors[corpus_id])

    with _lock:
        if corpus_id in pipelines:
            return pipelines[corpus_id]
        spec = CORPORA[corpus_id]
        try:
            logger.info("Loading RAG pipeline for %s ...", spec.title)
            pipeline = RAGPipeline(spec)
            pipelines[corpus_id] = pipeline
            startup_errors.pop(corpus_id, None)
            logger.info("RAG pipeline ready for %s. Source: %s", spec.title, spec.source_file)
            return pipeline
        except (CorpusReadError, VectorStoreError, RuntimeError) as exc:
            logger.error("Failed to initialize %s pipeline: %s", corpus_id, exc)
            startup_errors[corpus_id] = str(exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    pipelines.clear()


app = FastAPI(title="Epic RAG Chat", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WarmupRequest(BaseModel):
    corpus: str


@app.get("/health")
def health():
    return {
        "status": "ok" if pipelines else "error",
        "ready": {corpus_id: corpus_id in pipelines for corpus_id in CORPORA},
        "detail": startup_errors or None,
    }


@app.post("/warmup")
def warmup(payload: WarmupRequest):
    ensure_pipeline(payload.corpus)
    return {"ready": True, "corpus": payload.corpus}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    pipeline = ensure_pipeline(payload.corpus)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer, sources = pipeline.ask(question, history=payload.history)
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(
        answer=answer,
        sources=[
            SourceChunk(index=i, content=chunk)
            for i, chunk in enumerate(sources, start=1)
        ],
    )


@app.post("/tts")
async def tts(payload: TtsRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        audio = await synthesize_speech(text)
    except Exception as exc:
        logger.exception("TTS failed")
        raise HTTPException(
            status_code=502,
            detail=f"Could not generate speech with {settings.tts_voice}: {exc}",
        ) from exc
    return Response(content=audio, media_type="audio/mpeg")
