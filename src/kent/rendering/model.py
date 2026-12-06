"""Gaussian model loading and feature manipulation."""

import sys
from pathlib import Path

from kent.config import GAUSSIAN_AVATARS_DIR

if str(GAUSSIAN_AVATARS_DIR) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))

import numpy as np
import torch
from gaussian_renderer import FlameGaussianModel
from plyfile import PlyData


def reset_flame_params(gaussians: FlameGaussianModel):
    """Reset FLAME parameters to neutral pose."""
    gaussians.update_mesh_by_param_dict(
        {
            "expr": torch.zeros(1, gaussians.n_expr),
            "rotation": torch.zeros(1, 3),
            "neck": torch.zeros(1, 3),
            "jaw": torch.zeros(1, 3),
            "eyes": torch.zeros(1, 6),
            "translation": torch.zeros(1, 3),
        }
    )


def load_plain_avatar(
    point_path: Path,
    sh_degree: int = 3,
) -> "FlameGaussianModel":
    """Load an avatar PLY without an `is_accessory` field and reset FLAME to the neutral pose."""
    gaussians = FlameGaussianModel(sh_degree=sh_degree)
    gaussians.load_ply(str(point_path), has_target=False, motion_path=None)

    reset_flame_params(gaussians)

    return gaussians


def assert_ply_finite(plydata: PlyData, point_path: Path) -> None:
    """Raise if any vertex attribute is non-finite (e.g. an opacity of exactly 1.0 becomes a +inf logit and yields NaN gradients)."""
    data = plydata["vertex"].data
    bad = {
        name: int((~np.isfinite(np.asarray(data[name], dtype=np.float64))).sum())
        for name in data.dtype.names
    }
    bad = {name: n for name, n in bad.items() if n}
    if bad:
        raise ValueError(
            f"{point_path}: non-finite values in {bad}. Re-export the asset "
            "(align_accessory.py clamps opacity logits) or clamp them before attacking."
        )


def load_gaussians_with_accessory(
    point_path: Path,
    sh_degree: int = 3,
) -> tuple[FlameGaussianModel, torch.Tensor]:
    """Load a combined avatar+accessory PLY; return (gaussians, boolean accessory mask on CUDA)."""
    plydata = PlyData.read(str(point_path))
    assert_ply_finite(plydata, point_path)
    is_accessory = np.array(plydata["vertex"]["is_accessory"])
    accessory_mask = torch.from_numpy(is_accessory > 0.5)

    gaussians = FlameGaussianModel(sh_degree=sh_degree)
    gaussians.load_ply(str(point_path), has_target=False, motion_path=None)

    reset_flame_params(gaussians)

    return gaussians, accessory_mask.cuda()


def get_targeted_features(
    gaussians: FlameGaussianModel, features_type: str
) -> torch.Tensor:
    """Return the parameter tensor for `features_type` (DC, AC, DCAC, pos, scale, rot, opacity)."""
    match features_type:
        case "DC":
            return gaussians._features_dc
        case "AC":
            return gaussians._features_rest
        case "DCAC":
            return torch.cat([gaussians._features_dc, gaussians._features_rest], dim=1)
        case "pos":
            return gaussians._xyz
        case "scale":
            return gaussians._scaling
        case "rot":
            return gaussians._rotation
        case "opacity":
            return gaussians._opacity
        case _:
            raise ValueError(f"Unsupported features type: {features_type}")


def set_targeted_features(
    gaussians: FlameGaussianModel, features_type: str, new_values: torch.Tensor
) -> None:
    """Assign `new_values` to the parameter selected by `features_type` (DC, AC, DCAC, pos, scale, rot, opacity)."""
    match features_type:
        case "DC":
            gaussians._features_dc = new_values
        case "AC":
            gaussians._features_rest = new_values
        case "DCAC":
            gaussians._features_dc = new_values[:, :1, :]
            gaussians._features_rest = new_values[:, 1:, :]
        case "pos":
            gaussians._xyz = new_values
        case "scale":
            gaussians._scaling = new_values
        case "rot":
            gaussians._rotation = new_values
        case "opacity":
            gaussians._opacity = new_values
        case _:
            raise ValueError(f"Unsupported features type: {features_type}")
