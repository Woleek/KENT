"""Ground-truth identity references.

Neither reference contains x_ref (:func:`select_frontal_gt`, the photo KENT optimizes
against) or photos captured at the same instant.

* 1:1 verifies against one held-out photo (:func:`select_verification_gt`).
* Rank-K and VRL use the mean embedding of the remaining photos (:func:`gallery_prototype`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _gt_image_paths(subject: str) -> list[Path]:
    """Sorted GT image paths for ``subject``."""
    from ..layout import gt_dir

    directory = gt_dir(subject)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"GT image directory not found: {directory}")
    paths = sorted(
        p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {directory}")
    return paths


def select_frontal_gt(subject: str) -> Path:
    """Frontal GT photo (x_ref): camera ``_08`` / serial ``222200037``, else the nearest slot to 08."""
    paths = _gt_image_paths(subject)
    frontal = [p for p in paths if p.stem.endswith("_08") or "222200037" in p.stem]
    if frontal:
        return frontal[0]
    return min(
        paths,
        key=lambda p: (
            abs(int(p.stem[-2:]) - 8) if p.stem[-2:].isdigit() else 99,
            p.name,
        ),
    )


def _capture_meta(paths: list[Path]) -> dict[str, dict]:
    """Camera, capture-time coordinate ``t`` and same-instant key per GT photo name.

    Handles two naming formats: ``{s}_cam_{serial}_{frame}_{cam}.png`` (``t = s / (n_cam - 1)``)
    and ``{i}_{frame}_{cam}.png`` (instant ``i // 2``).
    """
    counts: dict[str, int] = {}
    for p in paths:
        cam = p.stem.split("_")[-1]
        counts[cam] = counts.get(cam, 0) + 1
    meta = {}
    for p in paths:
        parts = p.stem.split("_")
        if parts[1] == "cam":
            s, frame, cam = int(parts[0]), parts[3], parts[4]
            pos = s / (counts[cam] - 1) if counts[cam] > 1 else 0.0
            meta[p.name] = {"cam": cam, "t": pos, "inst": (frame, round(pos, 9))}
        else:
            i, cam = int(parts[0]), parts[2]
            meta[p.name] = {"cam": cam, "t": float(i // 2), "inst": i // 2}
    return meta


def heldout_gt_paths(subject: str) -> list[Path]:
    """All GT photos of ``subject`` except x_ref and the photos captured at its instant."""
    paths = _gt_image_paths(subject)
    meta = _capture_meta(paths)
    inst = meta[select_frontal_gt(subject).name]["inst"]
    return [p for p in paths if meta[p.name]["inst"] != inst]


def select_verification_gt(subject: str) -> Path:
    """Held-out 1:1 reference: from x_ref's camera (else nearest to ``08``), farthest in time from x_ref."""
    paths = _gt_image_paths(subject)
    meta = _capture_meta(paths)
    mx = meta[select_frontal_gt(subject).name]

    def key(p: Path):
        m = meta[p.name]
        cam_pen = 0 if m["cam"] == mx["cam"] else 1 + abs(int(m["cam"]) - 8)
        return (cam_pen, -abs(m["t"] - mx["t"]), p.name)

    return min(heldout_gt_paths(subject), key=key)


def load_gt_image(path: Path) -> torch.Tensor:
    """Load a GT photo as an HWC RGB ``float`` tensor in ``[0, 1]``."""
    from kent.utils import load_image_from_file

    return load_image_from_file(str(path)).permute(1, 2, 0)


def gallery_prototype(subject: str, embedder: "FaceEmbedder") -> torch.Tensor:
    """Mean L2-normalized embedding of the held-out GT photos, as a ``(1, D)`` tensor.

    Photos without a detected face are skipped; raises if none remain.
    """
    from .. import fr

    paths = heldout_gt_paths(subject)
    embeddings: list[torch.Tensor] = []
    for path in paths:
        image = load_gt_image(path)
        emb = fr.embed(embedder, image)
        if emb is not None:
            embeddings.append(emb.reshape(1, -1).float())

    if not embeddings:
        raise RuntimeError(
            f"No faces detected in any GT photo for subject '{subject}'. "
            "Cannot build a gallery prototype."
        )

    mean = torch.cat(embeddings, dim=0).mean(dim=0, keepdim=True)
    norm = torch.norm(mean, p=2, dim=1, keepdim=True).clamp(min=1e-12)
    return mean / norm


__all__ = [
    "select_frontal_gt",
    "select_verification_gt",
    "heldout_gt_paths",
    "load_gt_image",
    "gallery_prototype",
]
