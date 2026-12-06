"""Kernel Inception Distance between masked face crops and real GT face crops.

Lower means the masked faces are closer to the real-face distribution. The real
reference spans all subjects.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from ..metrics import MetricInput, MetricResult, register
from .common import crop_to_box, face_box, paired_face_crops

#: GT photos sampled per subject for the real reference.
_GT_PER_SUBJECT: int = 3
#: Upper bound on the KID subset size.
_KID_SUBSET_CAP: int = 50
#: Number of random subset draws.
_KID_SUBSETS: int = 100


@lru_cache(maxsize=1)
def _real_gt_crops() -> torch.Tensor:
    """Real face crops from up to ``_GT_PER_SUBJECT`` GT photos per subject, as [N, 3, H, W]."""
    from ...layout import subjects as all_subjects
    from ...provision.gt import _gt_image_paths, load_gt_image

    crops: list[torch.Tensor] = []
    for subject in all_subjects():
        for path in _gt_image_paths(subject)[:_GT_PER_SUBJECT]:
            image = load_gt_image(path)
            try:
                crops.append(crop_to_box(image, face_box(image)))
            except Exception:
                continue
    if not crops:
        raise RuntimeError("KID: no real GT face crops could be built.")
    return torch.stack(crops)


def _masked_crops(inp: MetricInput) -> torch.Tensor:
    """Masked face crops for the fold's subjects, as [N, 3, H, W]."""
    crops = [
        pair[1]
        for subject in inp.subjects
        if (pair := paired_face_crops(inp.method, inp.fold, subject)) is not None
    ]
    if not crops:
        raise RuntimeError(f"KID: no masked crops for {inp.method}/{inp.fold}.")
    return torch.stack(crops)


@register("kid", "per_set", aggregate=None)
def metric_kid(inp: MetricInput) -> MetricResult:
    """KID between the masked and real sets; ``kid_mean`` and ``kid_std`` are scaled by 100. NaN if a set is too small."""
    from torchmetrics.image.kid import KernelInceptionDistance

    result = MetricResult(metric="kid", method=inp.method, fold=inp.fold)

    try:
        real = _real_gt_crops()
        fake = _masked_crops(inp)
    except RuntimeError:
        result.aggregate = {"kid_mean": float("nan"), "kid_std": float("nan"),
                            "n_real": 0.0, "n_fake": 0.0, "subset_size": 0.0}
        return result

    subset_size = min(_KID_SUBSET_CAP, real.shape[0], fake.shape[0])
    if subset_size < 2:
        result.aggregate = {"kid_mean": float("nan"), "kid_std": float("nan"),
                            "n_real": float(real.shape[0]), "n_fake": float(fake.shape[0]),
                            "subset_size": float(subset_size)}
        return result

    kid = KernelInceptionDistance(
        subset_size=subset_size, subsets=_KID_SUBSETS, normalize=True
    ).to(inp.device)
    kid.update(real.to(inp.device), real=True)
    kid.update(fake.to(inp.device), real=False)
    mean, std = kid.compute()

    result.aggregate = {
        "kid_mean": float(mean) * 100.0,
        "kid_std": float(std) * 100.0,
        "n_real": float(real.shape[0]),
        "n_fake": float(fake.shape[0]),
        "subset_size": float(subset_size),
    }
    return result


__all__ = ["metric_kid"]
