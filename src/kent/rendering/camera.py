"""Camera setup and Gaussian splatting rendering."""

import sys
from copy import copy as shallow_copy
from pathlib import Path

from kent.config import GAUSSIAN_AVATARS_DIR

if str(GAUSSIAN_AVATARS_DIR) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))

import numpy as np
import torch
from gaussian_renderer import FlameGaussianModel, render
from PIL import Image

from utils.viewer_utils import OrbitCamera


class PipelineConfig:
    """Configuration for Gaussian splatting rendering pipeline."""

    debug: bool = False
    compute_cov3D_python: bool = False
    convert_SHs_python: bool = False
    antialiasing: bool = False

    def __init__(self, **kwargs):
        self.background_color = kwargs.get("background_color", [1, 1, 1])
        self.slider_scaling_modifier = kwargs.get("slider_scaling_modifier", 1.0)


def prepare_camera(root_cam: OrbitCamera):
    """Wrap an OrbitCamera into the camera object the renderer expects."""
    class Cam:
        FoVx = float(np.radians(root_cam.fovx))
        FoVy = float(np.radians(root_cam.fovy))
        image_height = root_cam.image_height
        image_width = root_cam.image_width
        world_view_transform = (
            torch.tensor(root_cam.world_view_transform).float().cuda().T
        )
        full_proj_transform = (
            torch.tensor(root_cam.full_proj_transform).float().cuda().T
        )
        camera_center = torch.tensor(root_cam.pose[:3, 3]).cuda()

    return Cam


def render_single_frame(
    gaussians: FlameGaussianModel,
    root_cam: OrbitCamera,
    pipeline: PipelineConfig,
) -> torch.Tensor:
    """Render one frame and return an (H, W, C) tensor in [0, 1]."""
    cam = prepare_camera(root_cam)
    rendering = render(
        cam,
        gaussians,
        pipeline,
        torch.tensor(pipeline.background_color).type(torch.float32).cuda(),
        scaling_modifier=pipeline.slider_scaling_modifier,
    )["render"]  # (C, H, W)

    # The renderer only clamps the minimum.
    rendering = torch.clamp(rendering, 0.0, 1.0)

    return rendering.permute(1, 2, 0)  # (H, W, C)


def render_without_accessory(
    gaussians: FlameGaussianModel,
    accessory_mask: torch.Tensor,
    root_cam: OrbitCamera,
    pipeline: PipelineConfig,
) -> torch.Tensor:
    """Render the avatar with accessory opacity set to a large negative logit (alpha ~ 0).

    Works on a shallow copy and reassigns `_opacity` instead of mutating it, so `gaussians` is unchanged.
    """
    clean = shallow_copy(gaussians)
    opacity = clean._opacity.clone()
    opacity[accessory_mask] = -50.0
    clean._opacity = opacity
    return render_single_frame(clean, root_cam, pipeline)


def render_frontal(
    ply: Path,
    output: Path,
    width: int = 960,
    height: int = 540,
    radius: float = 1.0,
    fovy: float = 20.0,
) -> Path:
    """Render a frontal frame of a Gaussian avatar PLY and save it as PNG."""
    from .model import load_gaussians_with_accessory, load_plain_avatar

    try:
        gaussians, _ = load_gaussians_with_accessory(ply)
    except (KeyError, ValueError):
        gaussians = load_plain_avatar(ply)

    pipeline = PipelineConfig(background_color=[1.0, 1.0, 1.0])
    cam = OrbitCamera(width, height, r=int(radius), fovy=int(fovy), convention="opencv")
    rgb = render_single_frame(gaussians, cam, pipeline)
    img = (rgb.detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(output)
    return output
