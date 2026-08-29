from typing import Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    history: list[ChatTurn] = Field(default_factory=list)
    corpus: Literal["mahabharata", "gita"] = "mahabharata"


class SourceChunk(BaseModel):
    index: int
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk] = []


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000)
