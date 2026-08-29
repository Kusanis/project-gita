"""Neural TTS via Microsoft Edge voices (Ryan GB)."""

from __future__ import annotations

import logging

import edge_tts

from app.config import settings

logger = logging.getLogger(__name__)


async def synthesize_speech(text: str) -> bytes:
    voice = settings.tts_voice
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=settings.tts_rate,
        pitch=settings.tts_pitch,
    )
    chunks: list[bytes] = []
    async for message in communicate.stream():
        if message["type"] == "audio":
            chunks.append(message["data"])
    audio = b"".join(chunks)
    if not audio:
        raise RuntimeError(f"TTS produced no audio for voice '{voice}'.")
    logger.info("Synthesized %s bytes with %s", len(audio), voice)
    return audio
