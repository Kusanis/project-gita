"""Gradio chatbot for the Bhagavad Gita RAG pipeline.

Run from the backend directory:

    .\\.venv\\Scripts\\python.exe gradio_gita.py
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gradio as gr

from app.rag.chain import RAGPipeline
from app.rag.corpus import GITA
from app.schemas import ChatTurn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import spaces
except ImportError:  # local runs without the Spaces ZeroGPU helper
    spaces = None


def _zerogpu(duration: int = 150):
    """Required on free ZeroGPU Spaces; no-op locally if `spaces` is missing."""

    def deco(fn):
        if spaces is None:
            return fn
        return spaces.GPU(duration=duration)(fn)

    return deco


STARTERS = [
    "I freeze when I have to act, even though I know what is right. What does Krishna say?",
    "Work consumes me and I cannot rest. How does the Gita speak to action without clinging?",
    "I feel an inner war I cannot name. What does Arjuna's battlefield have to do with that?",
]

_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Loading Gita RAG pipeline for Gradio ...")
        _pipeline = RAGPipeline(GITA)
        logger.info("Gita RAG pipeline ready.")
    return _pipeline


def _content_to_text(content: object) -> str:
    """Normalize Gradio 5/6 message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif "text" in block:
                    parts.append(str(block.get("text") or ""))
        return " ".join(part for part in parts if part).strip()
    return str(content).strip()


def _history_to_turns(history: list) -> list[ChatTurn]:
    """Accept Gradio message dicts or legacy [user, assistant] pairs."""
    turns: list[ChatTurn] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = _content_to_text(item.get("content"))
            if not content:
                continue
            if role == "user":
                turns.append(ChatTurn(role="user", content=content))
            elif role in ("assistant", "bot"):
                turns.append(ChatTurn(role="assistant", content=content))
            continue
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            user_text = _content_to_text(item[0])
            bot_text = _content_to_text(item[1])
            if user_text:
                turns.append(ChatTurn(role="user", content=user_text))
            if bot_text:
                turns.append(ChatTurn(role="assistant", content=bot_text))
    return turns[-12:]


@_zerogpu(duration=150)
def respond(message: object, history: list) -> str:
    text = _content_to_text(message)
    if not text:
        return "Say a little about what you are facing, and we can sit with it."
    try:
        pipeline = get_pipeline()
        answer, _sources = pipeline.ask(text, history=_history_to_turns(history))
        return answer
    except Exception as exc:
        logger.exception("Gradio chat failed")
        return f"I could not answer just now: {exc}"


def build_app() -> gr.ChatInterface:
    return gr.ChatInterface(
        fn=respond,
        title="Sit with Krishna",
        description="Bring what you are actually facing. A verse will come if it fits, then what it means for you.",
        examples=STARTERS,
        chatbot=gr.Chatbot(
            height=520,
            placeholder="Speak as you would to someone who knows you.",
            show_label=False,
            render_markdown=True,
        ),
        textbox=gr.Textbox(
            placeholder="What are you facing? Duty, fear, grief, restlessness…",
            container=False,
            scale=7,
            submit_btn=True,
            lines=2,
            max_lines=8,
        ),
        fill_height=True,
        analytics_enabled=False,
    )


def main() -> None:
    # Warm the index before opening the UI so the first reply is not a long wait.
    get_pipeline()
    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="stone",
        neutral_hue="stone",
        font=gr.themes.GoogleFont("Source Serif 4"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    )
    app = build_app()
    app.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
        theme=theme,
        css=".gradio-container { max-width: 820px !important; }",
    )


if __name__ == "__main__":
    main()
