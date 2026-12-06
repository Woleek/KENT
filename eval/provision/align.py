"""Face detection and square face crops (used by the quality metrics).

Each helper takes an HWC RGB ``[0, 1]`` tensor and uses the InsightFace detector from ``kent.models``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from kent.models.base import (
    FaceDetection,
    FaceNotDetectedError,
    detect_face_for_embed,
    get_shared_insightface_detector,
)


def _ctx_id() -> int:
    """Detector context id: GPU (0) if CUDA is available, else CPU (-1)."""
    return 0 if torch.cuda.is_available() else -1


def _to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
    """Convert an HWC RGB ``[0, 1]`` tensor to a ``uint8`` HWC RGB array."""
    arr = image.detach().cpu().clamp(0.0, 1.0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def _detect(image: torch.Tensor) -> FaceDetection:
    """Detect the primary face, raising :class:`FaceNotDetectedError` on a miss."""
    detector = get_shared_insightface_detector(_ctx_id())
    detection = detect_face_for_embed(image, detector)
    if detection is None:
        raise FaceNotDetectedError("No face detected for alignment crop.")
    return detection


def _to_image_tensor(crop: np.ndarray) -> torch.Tensor:
    """Convert a ``uint8`` HWC RGB crop back to an HWC ``[0, 1]`` CPU tensor."""
    return torch.from_numpy(crop.astype(np.float32) / 255.0)


@dataclass(frozen=True)
class SquareCropBox:
    """Square crop box in pixel coordinates; may extend past the image (white-padded)."""

    left: int
    top: int
    side: int


def _square_box(bbox: np.ndarray, margin: float) -> SquareCropBox:
    """Square crop box: bbox-centred, sized to the longer side ``*(1+margin)``."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = max(x2 - x1, y2 - y1) / 2.0 * (1.0 + margin)
    if half <= 0:
        raise ValueError("Degenerate face bbox: non-positive crop size.")
    return SquareCropBox(
        left=int(round(cx - half)),
        top=int(round(cy - half)),
        side=int(round(2.0 * half)),
    )


def _crop_square(
    img: np.ndarray,
    box: SquareCropBox,
    out_size: int,
    pad_value: int = 255,
) -> np.ndarray:
    """Extract ``box`` from ``img`` and resize to ``out_size``, padding out-of-bounds with ``pad_value``."""
    h, w = img.shape[:2]
    left, top, side = box.left, box.top, box.side
    canvas = np.full((side, side, 3), pad_value, dtype=img.dtype)

    src_x0, src_y0 = max(left, 0), max(top, 0)
    src_x1, src_y1 = min(left + side, w), min(top + side, h)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0, dst_y0 = src_x0 - left, src_y0 - top
        canvas[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = (
            img[src_y0:src_y1, src_x0:src_x1]
        )

    return cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)


__all__ = ["SquareCropBox"]
