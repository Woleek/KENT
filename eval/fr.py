"""Harness-facing wrapper over ``kent.models`` for the four FR surrogates.

Embedders are cached per ``(name, device)`` and self-aligning. Each takes one HWC RGB
``[0, 1]`` tensor and returns an L2-normalized ``(1, D)`` embedding. ``kent.models``
imports are deferred so importing this module stays cheap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder

# Keyed by (model name, device string).
_SURROGATE_CACHE: dict[tuple[str, str], "FaceEmbedder"] = {}


def _device_str(device: torch.device | str) -> str:
    return str(device if isinstance(device, torch.device) else torch.device(device))


def load_surrogate(name: str, device: torch.device | str) -> "FaceEmbedder":
    """Load (and cache) the FR surrogate ``name`` from :data:`eval.layout.SURROGATES`."""
    key = (name, _device_str(device))
    cached = _SURROGATE_CACHE.get(key)
    if cached is not None:
        return cached

    from kent.models import get_verification_model

    embedder = get_verification_model(name, device=device)
    _SURROGATE_CACHE[key] = embedder
    return embedder


def load_surrogates(device: torch.device | str) -> dict[str, "FaceEmbedder"]:
    """Load all surrogates as ``{name: embedder}``."""
    from .layout import SURROGATES

    return {name: load_surrogate(name, device) for name in SURROGATES}


def embed(embedder: "FaceEmbedder", image: torch.Tensor) -> torch.Tensor | None:
    """Embed one HWC RGB ``[0, 1]`` image without gradients; return ``(1, D)``, or ``None`` if no face is found."""
    from kent.models import FaceNotDetectedError

    try:
        with torch.no_grad():
            emb = embedder.embed(image)
    except FaceNotDetectedError:
        return None
    if emb is None:
        return None
    return emb


def threshold(name: str) -> float:
    """Per-model cosine threshold at TAR@FAR<=1e-3."""
    from kent.models import get_model_spec

    value = get_model_spec(name).threshold
    if value is None:
        raise ValueError(
            f"No calibrated threshold registered for surrogate '{name}'."
        )
    return float(value)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity of two ``(D,)`` or ``(1, D)`` embeddings."""
    va = a.reshape(1, -1).float()
    vb = b.reshape(1, -1).float()
    return float(torch.cosine_similarity(va, vb, dim=1).item())


__all__ = [
    "load_surrogate",
    "load_surrogates",
    "embed",
    "threshold",
    "cosine",
]
