"""Full-reference perceptibility metrics on face crops: LPIPS, SSIM, PSNR.

Higher LPIPS, lower SSIM and lower PSNR mean a more visible change.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from ..metrics import MetricInput, MetricResult, register
from .common import mean_aggregate, paired_face_crops


@lru_cache(maxsize=4)
def _lpips_model(device_str: str):
    """LPIPS (AlexNet), cached per device."""
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    model = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    return model.to(device_str).eval()


def _score_lpips(clean: torch.Tensor, masked: torch.Tensor, device: torch.device) -> float:
    model = _lpips_model(str(device))
    with torch.no_grad():
        value = model(masked.unsqueeze(0).to(device), clean.unsqueeze(0).to(device))
    return float(value)


def _score_ssim(clean: torch.Tensor, masked: torch.Tensor, device: torch.device) -> float:
    from torchmetrics.functional.image import structural_similarity_index_measure

    value = structural_similarity_index_measure(
        masked.unsqueeze(0).to(device), clean.unsqueeze(0).to(device), data_range=1.0
    )
    return float(value)


def _score_psnr(clean: torch.Tensor, masked: torch.Tensor, device: torch.device) -> float:
    from torchmetrics.functional.image import peak_signal_noise_ratio

    value = peak_signal_noise_ratio(
        masked.unsqueeze(0).to(device), clean.unsqueeze(0).to(device), data_range=1.0
    )
    return float(value)


def _make_metric(name: str, score_fn):
    """Register a per-image metric that applies ``score_fn`` to each (clean, masked) crop pair."""

    def _metric(inp: MetricInput) -> MetricResult:
        result = MetricResult(metric=name, method=inp.method, fold=inp.fold)
        for subject in inp.subjects:
            crops = paired_face_crops(inp.method, inp.fold, subject)
            if crops is None:
                continue
            clean, masked = crops
            result.per_subject[subject] = {name: score_fn(clean, masked, inp.device)}
        result.aggregate = mean_aggregate(name)(result.per_subject)
        return result

    register(name, "per_image", aggregate=mean_aggregate(name))(_metric)
    return _metric


metric_lpips = _make_metric("lpips", _score_lpips)
metric_ssim = _make_metric("ssim", _score_ssim)
metric_psnr = _make_metric("psnr", _score_psnr)

__all__ = ["metric_lpips", "metric_ssim", "metric_psnr"]
