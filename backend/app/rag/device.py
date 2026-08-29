"""Torch device helper — CUDA when ZeroGPU allocates a card, else CPU."""

from __future__ import annotations


def torch_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
