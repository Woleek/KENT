"""VGG-19 conv4_2/conv5_2 feature extractor for the content loss (as in CLIPGaussian).

Layers "21" -> conv4_2 and "31" -> conv5_2, ImageNet mean/std normalization, frozen weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

_VGG_LAYER_MAP: dict[str, str] = {"21": "conv4_2", "31": "conv5_2"}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _imagenet_normalize(image_chw: torch.Tensor) -> torch.Tensor:
    device = image_chw.device
    mean = torch.tensor(_IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=device).view(3, 1, 1)
    return (image_chw - mean) / std


class VGGFeatureExtractor(nn.Module):
    """Frozen VGG-19 returning a dict of named feature maps."""

    def __init__(self, device: torch.device):
        super().__init__()
        vgg = models.vgg19(weights="DEFAULT").features.to(device).eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg
        self.layer_map = _VGG_LAYER_MAP

    def forward(self, image_chw: torch.Tensor) -> dict[str, torch.Tensor]:
        if image_chw.dim() == 3:
            image_chw = image_chw.unsqueeze(0)
        x = _imagenet_normalize(image_chw)
        out: dict[str, torch.Tensor] = {}
        max_idx = max(int(k) for k in self.layer_map)
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.layer_map:
                out[self.layer_map[name]] = x
            if int(name) >= max_idx:
                break
        return out


def vgg_content_loss(
    render_features: dict[str, torch.Tensor],
    anchor_features: dict[str, torch.Tensor],
) -> torch.Tensor:
    """MSE between render and anchor VGG feature maps, summed over named layers."""
    loss = torch.zeros((), device=next(iter(render_features.values())).device)
    for layer_name in render_features:
        loss = loss + ((render_features[layer_name] - anchor_features[layer_name]) ** 2).mean()
    return loss
