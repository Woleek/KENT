"""Modified-area footprint: percent of the visible face (non-white pixels) changed vs the clean render.

A pixel counts as changed when its largest per-channel absolute difference
exceeds a small render-noise floor. Lower means a smaller footprint.
"""

from __future__ import annotations

import torch

from ..metrics import MetricInput, MetricResult, register
from .common import mean_aggregate, paired_face_crops

#: A clean pixel is background when every channel exceeds this.
_WHITE_MIN: float = 0.95
#: A pixel is changed when its max per-channel difference exceeds this; it only excludes render noise.
_NOISE_FLOOR: float = 0.01


def _score_mod_area(
    clean: torch.Tensor, masked: torch.Tensor, device: torch.device
) -> float:
    """Percent of non-white clean pixels that ``masked`` changes."""
    content = clean.amin(dim=0) <= _WHITE_MIN
    changed = (masked - clean).abs().amax(dim=0) > _NOISE_FLOOR
    n_content = int(content.sum())
    if n_content == 0:
        return float("nan")
    return 100.0 * int((changed & content).sum()) / n_content


@register("mod_area", "per_image", aggregate=mean_aggregate("mod_area"))
def metric_mod_area(inp: MetricInput) -> MetricResult:
    """Per-subject modified-area percentage, with the fold mean as aggregate."""
    result = MetricResult(metric="mod_area", method=inp.method, fold=inp.fold)
    for subject in inp.subjects:
        crops = paired_face_crops(inp.method, inp.fold, subject)
        if crops is None:
            continue
        clean, masked = crops
        result.per_subject[subject] = {"mod_area": _score_mod_area(clean, masked, inp.device)}
    result.aggregate = mean_aggregate("mod_area")(result.per_subject)
    return result


__all__ = ["metric_mod_area", "_score_mod_area"]
