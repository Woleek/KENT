"""Retrieval gallery for rank-K and VRL: subject prototypes and CelebA distractor embeddings."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from kent import config

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder

# Cache dict with keys {"embeddings", "identities", "model", "variant"}; "embeddings"
# maps an identity key to a (D,) float32 L2-normalized vector.
#: Distractor-embedding cache dir; override with ``DISTRACTOR_CACHE_DIR``.
DISTRACTOR_CACHE_DIR: Path = Path(os.environ.get("DISTRACTOR_CACHE_DIR", str(config.DATASETS_DIR / "CelebA")))

#: Models whose distractor cache was built with weights identical to ours.
_MD5_VERIFIED_MODELS: frozenset[str] = frozenset({"ir152", "irse50", "mobileface", "facenet"})


def _cache_dir() -> Path:
    from ..layout import RESULTS_DIR

    return RESULTS_DIR / "cache"


def _prototype_cache_path(model_name: str) -> Path:
    return _cache_dir() / f"prototypes_heldout_{model_name}.pt"


def build_subject_prototypes(
    model_name: str,
    embedder: "FaceEmbedder",
    subjects: "list[str] | None" = None,
    use_cache: bool = True,
) -> dict[str, torch.Tensor]:
    """Mean L2-normalized GT-photo embedding per subject, as ``{subject: (1, D)}``.

    Defaults to all subjects. Results are cached on disk per ``model_name``.
    """
    from ..provision.gt import gallery_prototype

    if subjects is None:
        from ..layout import subjects as layout_subjects

        subjects = layout_subjects()

    device = embedder.device
    cache_path = _prototype_cache_path(model_name)

    cache: dict[str, torch.Tensor] = {}
    if use_cache and cache_path.exists():
        raw = torch.load(cache_path, weights_only=False)
        cache = {name: torch.as_tensor(vec).float() for name, vec in raw.items()}

    prototypes: dict[str, torch.Tensor] = {}
    dirty = False
    for subject in subjects:
        cached = cache.get(subject)
        if cached is not None:
            prototypes[subject] = cached.reshape(1, -1).float().to(device)
            continue
        proto = gallery_prototype(subject, embedder)
        prototypes[subject] = proto
        cache[subject] = proto.detach().cpu().reshape(-1).float()
        dirty = True

    if use_cache and dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: vec for name, vec in cache.items()}, cache_path)

    return prototypes


def load_distractors(
    model_name: str,
    embedder: "FaceEmbedder | None" = None,
    device: "torch.device | str | None" = None,
) -> "torch.Tensor | None":
    """Load CelebA distractor embeddings as an (N, D) L2-normalized tensor, or None if the cache is absent.

    Warns if the cache is unverified for the model or its dimension mismatches ``embedder``.
    """
    path = DISTRACTOR_CACHE_DIR / f"gallery_emb_{model_name}.pt"
    if not path.exists():
        warnings.warn(
            f"Distractor cache missing for '{model_name}': {path}. "
            "Rank-K gallery will fall back to subject prototypes only.",
            stacklevel=2,
        )
        return None

    if model_name not in _MD5_VERIFIED_MODELS:
        warnings.warn(
            f"Distractor cache for '{model_name}' is not MD5-verified against our "
            "weights; the cache may come from a different checkpoint. Confirm it "
            "was built with our checkpoint before trusting rank-K for this fold.",
            stacklevel=2,
        )

    blob = torch.load(path, weights_only=False)
    embeddings = blob["embeddings"]
    keys = list(embeddings)
    matrix = torch.from_numpy(
        np.stack([np.asarray(embeddings[k], dtype=np.float32) for k in keys], axis=0)
    )

    if embedder is not None and matrix.shape[1] != embedder.spec.embedding_dim:
        warnings.warn(
            f"Distractor cache dim {matrix.shape[1]} != embedder dim "
            f"{embedder.spec.embedding_dim} for '{model_name}'; cache likely "
            "built with different weights.",
            stacklevel=2,
        )

    matrix = matrix / matrix.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    if device is not None:
        matrix = matrix.to(device)
    elif embedder is not None:
        matrix = matrix.to(embedder.device)
    return matrix


__all__ = ["build_subject_prototypes", "load_distractors"]
