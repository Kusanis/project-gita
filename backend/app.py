"""Hugging Face Spaces entrypoint for the Gita Gradio chatbot.

Works on free ZeroGPU Spaces: `respond` is decorated with `@spaces.GPU`
in `gradio_gita.py` so startup detection succeeds.
"""

from __future__ import annotations

import logging
import os
import threading

from gradio_gita import build_app, get_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

theme_css = ".gradio-container { max-width: 820px !important; }"

# Build the UI first so Spaces can bind the port quickly.
demo = build_app()


def _warm_pipeline() -> None:
    # Indexing is CPU-side; ZeroGPU is only claimed inside @spaces.GPU respond().
    try:
        get_pipeline()
    except Exception:
        logger.exception(
            "Gita pipeline failed to warm in the background; the first chat will retry."
        )


threading.Thread(target=_warm_pipeline, daemon=True, name="gita-warm").start()

if __name__ == "__main__":
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="stone",
        neutral_hue="stone",
        font=gr.themes.GoogleFont("Source Serif 4"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    )
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
        theme=theme,
        css=theme_css,
    )
