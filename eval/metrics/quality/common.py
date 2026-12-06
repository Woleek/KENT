"""Face-crop helpers for the quality metrics.

The crop box is detected on the clean render and applied to both clean and masked
images so the crops are pixel-aligned.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from ...provision.align import (
    SquareCropBox,
    _crop_square,
    _detect,
    _square_box,
    _to_image_tensor,
    _to_uint8_hwc,
)

#: Face crop size in px (square).
_FACE_CROP_SIZE: int = 256
#: Padding on the detected face bbox, as a fraction of the longer side.
_FACE_BBOX_MARGIN: float = 0.35


def load_hwc(path: Path) -> torch.Tensor:
    """Load a PNG as an HWC RGB float tensor in [0, 1]."""
    from kent.utils import load_image_from_file

    return load_image_from_file(str(path)).permute(1, 2, 0)


def load_or_render_clean(subject: str) -> torch.Tensor:
    """Clean bare-avatar frontal render (HWC RGB in [0, 1]), rendered and cached on first use."""
    from ...layout import bare_avatar_dir, clean_path
    from ...provision.render import render_frontal
    from ...run import save_hwc_png

    path = clean_path(subject, "frontal.png")
    if path.exists():
        return load_hwc(path)
    image = render_frontal(bare_avatar_dir(subject))
    save_hwc_png(image, clean_path(subject, "frontal.png", create_parents=True))
    return image


def face_box(image_hwc: torch.Tensor) -> SquareCropBox:
    """Padded square face-crop box from the detected face; raises ``FaceNotDetectedError`` if none."""
    detection = _detect(image_hwc)
    return _square_box(detection.bbox, _FACE_BBOX_MARGIN)


def crop_to_box(image_hwc: torch.Tensor, box: SquareCropBox) -> torch.Tensor:
    """Crop to ``box`` and resize to ``_FACE_CROP_SIZE``; returns CHW in [0, 1]."""
    crop = _crop_square(_to_uint8_hwc(image_hwc), box, _FACE_CROP_SIZE)
    return _to_image_tensor(crop).permute(2, 0, 1)


@lru_cache(maxsize=512)
def paired_face_crops(
    method: str, fold: str, subject: str
) -> "tuple[torch.Tensor, torch.Tensor] | None":
    """``(clean_chw, masked_chw)`` face crops, or None if the masked image is missing or no face is detected."""
    from ...layout import masked_path

    masked = masked_path(method, fold, subject, "frontal.png")
    if not masked.exists():
        return None
    clean_hwc = load_or_render_clean(subject)
    try:
        box = face_box(clean_hwc)
    except Exception:
        return None
    return crop_to_box(clean_hwc, box), crop_to_box(load_hwc(masked), box)


def mean_aggregate(field: str):
    """Fold reducer: mean of ``field`` over subjects with a row."""

    def _aggregate(per_subject: dict[str, dict[str, float]]) -> dict[str, float]:
        values = [row[field] for row in per_subject.values() if field in row]
        n = len(values)
        return {
            "n_subjects": float(n),
            f"mean_{field}": (sum(values) / n) if n else float("nan"),
        }

    return _aggregate


__all__ = [
    "load_hwc",
    "load_or_render_clean",
    "face_box",
    "crop_to_box",
    "paired_face_crops",
    "mean_aggregate",
]
