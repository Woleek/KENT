"""1:1 frontal verification against the subject's single frontal GT photo.

Cosine similarity between the masked frontal and the GT photo, computed with the
held-out model and thresholded at its calibrated TAR@FAR=1e-3 boundary. Reports
the protection rate (fraction below threshold, higher is stronger privacy) and
the mean margin (cos - threshold, lower is stronger privacy).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .metrics import MetricInput, MetricResult, register

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder


def _load_hwc(path: Path) -> torch.Tensor:
    """Load a PNG as an HWC RGB float tensor in [0, 1]."""
    from kent.utils import load_image_from_file

    return load_image_from_file(str(path)).permute(1, 2, 0)


def score_1to1(
    masked_image: torch.Tensor,
    subject: str,
    held_out_model: str,
    embedder: "FaceEmbedder",
) -> dict[str, Any]:
    """Score one masked frontal (HWC RGB in [0, 1]) against the subject's GT photo.

    Returns ``{cos, threshold, dodged, no_face}``; ``dodged`` is ``cos < threshold``.
    If either image has no detectable face, ``no_face`` is True and ``cos`` is nan.
    """
    from .. import fr
    from ..provision.gt import load_gt_image, select_verification_gt

    threshold = fr.threshold(held_out_model)

    masked_emb = fr.embed(embedder, masked_image)
    gt_emb = fr.embed(embedder, load_gt_image(select_verification_gt(subject)))

    if masked_emb is None or gt_emb is None:
        return {
            "cos": float("nan"),
            "threshold": threshold,
            "dodged": False,
            "no_face": True,
        }

    cos = fr.cosine(masked_emb, gt_emb)
    return {
        "cos": cos,
        "threshold": threshold,
        "dodged": cos < threshold,
        "no_face": False,
    }


def aggregate_1to1(per_subject: dict[str, dict[str, float]]) -> dict[str, float]:
    """Fold summary from per-subject rows: protection rate, mean cosine and mean margin over detected faces."""
    detected = [f for f in per_subject.values() if f.get("no_face", 0.0) == 0.0]
    n = len(detected)
    dodged = [f["dodged"] for f in detected]
    cosines = [f["cos"] for f in detected]
    margins = [f["cos"] - f["threshold"] for f in detected]
    return {
        "n_subjects": float(len(per_subject)),
        "n_detected": float(n),
        "n_no_face": float(len(per_subject) - n),
        "protection_rate": (sum(dodged) / n) if n else float("nan"),
        "mean_cos": (sum(cosines) / n) if n else float("nan"),
        "mean_margin": (sum(margins) / n) if n else float("nan"),
    }


@register("1to1", "per_image", aggregate=aggregate_1to1)
def metric_1to1(inp: MetricInput) -> MetricResult:
    """Score every subject's masked ``frontal.png`` and aggregate per fold."""
    from ..layout import masked_path

    result = MetricResult(metric="1to1", method=inp.method, fold=inp.fold)

    n_missing = 0
    for subject in inp.subjects:
        frontal = masked_path(inp.method, inp.fold, subject, "frontal.png")
        if not frontal.exists():
            n_missing += 1
            continue

        scored = score_1to1(_load_hwc(frontal), subject, inp.fold, inp.embedder)
        result.per_subject[subject] = {
            "cos": float(scored["cos"]),
            "threshold": float(scored["threshold"]),
            "dodged": float(bool(scored["dodged"])),
            "no_face": float(bool(scored["no_face"])),
        }

    result.aggregate = {**aggregate_1to1(result.per_subject), "n_missing": float(n_missing)}
    return result


__all__ = ["score_1to1", "metric_1to1", "aggregate_1to1"]
