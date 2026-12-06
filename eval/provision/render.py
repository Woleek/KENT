"""Rendering of bare and accessorized avatars at one geometry (960x540, FOVY=20, radius=1, white background).

Entry points are :func:`render_frontal` and :func:`render_grid` (the K x K VRL grid).
Returned images are detached HWC RGB ``[0, 1]`` CPU tensors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

#: Render geometry shared by every method.
FRONTAL_HEIGHT: int = 540
FRONTAL_WIDTH: int = 960
FRONTAL_RADIUS: float = 1.0
FRONTAL_FOVY: float = 20.0

#: Default VRL grid: K=9 (81 views) over ``(ox, oy)`` in ``[-0.5, 0.5]`` rad; the last pair is the unused roll axis.
DEFAULT_GRID_K: int = 9
DEFAULT_GRID_BOUNDARY: tuple[float, float, float, float, float, float] = (
    -0.5,
    0.5,
    -0.5,
    0.5,
    0.0,
    0.0,
)


def build_angle_grid(n: int, angle_range: float) -> np.ndarray:
    """Return ``n`` evenly-spaced angles from +angle_range down to -angle_range."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return np.linspace(angle_range, -angle_range, n)


def load_avatar(avatar_dir: Path):
    """Load ``avatar_dir/point_cloud.ply`` (with-accessory format if possible, else plain); return ``(gaussians, has_accessory)``."""
    from kent.rendering.model import (
        load_gaussians_with_accessory,
        load_plain_avatar,
    )

    ply_path = avatar_dir / "point_cloud.ply"
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY not found: {ply_path}")

    try:
        gaussians, _ = load_gaussians_with_accessory(ply_path)
        return gaussians, True
    except (KeyError, ValueError):
        gaussians = load_plain_avatar(ply_path)
        return gaussians, False


def _ensure_ga_path(ga_dir: Path) -> None:
    if str(ga_dir) not in sys.path:
        sys.path.insert(0, str(ga_dir))


def _init_camera(
    height: int = FRONTAL_HEIGHT,
    width: int = FRONTAL_WIDTH,
    radius: float = FRONTAL_RADIUS,
    fovy: float = FRONTAL_FOVY,
):
    """Create the ``PipelineConfig`` (white background) and ``OrbitCamera``."""
    from kent.config import GAUSSIAN_AVATARS_DIR
    from kent.rendering.camera import PipelineConfig

    _ensure_ga_path(GAUSSIAN_AVATARS_DIR)
    from utils.viewer_utils import OrbitCamera

    pipeline = PipelineConfig(background_color=[1.0, 1.0, 1.0])
    root_cam = OrbitCamera(width, height, r=int(radius), fovy=int(fovy), convention="opencv")
    return pipeline, root_cam


def render_at_angles(gaussians, root_cam, pipeline, ox: float, oy: float) -> torch.Tensor:
    """Render a single frame at orbit ``(ox, oy)``, then restore the camera."""
    from kent.rendering.camera import render_single_frame

    if ox != 0:
        root_cam.orbit_x(ox)
    if oy != 0:
        root_cam.orbit_y(oy)

    rgb = render_single_frame(gaussians, root_cam, pipeline)

    if oy != 0:
        root_cam.orbit_y(-oy)
    if ox != 0:
        root_cam.orbit_x(-ox)
    return rgb


def _to_cpu_image(rgb: torch.Tensor) -> torch.Tensor:
    """Detach, clamp to ``[0, 1]`` and move to CPU."""
    return rgb.detach().clamp(0.0, 1.0).cpu()


def render_frontal(avatar_dir: Path) -> torch.Tensor:
    """Render the frontal ``(0, 0)`` view as an HWC RGB ``[0, 1]`` tensor."""
    gaussians, _ = load_avatar(avatar_dir)
    pipeline, root_cam = _init_camera()
    rgb = render_at_angles(gaussians, root_cam, pipeline, 0.0, 0.0)
    return _to_cpu_image(rgb)


def render_grid(
    avatar_dir: Path,
    k: int = DEFAULT_GRID_K,
    boundary: tuple[float, float, float, float, float, float] = DEFAULT_GRID_BOUNDARY,
) -> list[tuple[float, float, torch.Tensor]]:
    """Render the K x K viewpoint grid.

    ``boundary`` is ``(ox_min, ox_max, oy_min, oy_max, oz_min, oz_max)`` in radians; the
    roll pair is ignored. Returns ``(ox, oy, image)`` tuples in row-major order (``ox``
    outer), so index ``ix * k + iy`` matches ``view_<i>.png``.
    """
    angles_x = _axis_angles(boundary[0], boundary[1], k)
    angles_y = _axis_angles(boundary[2], boundary[3], k)

    gaussians, _ = load_avatar(avatar_dir)
    pipeline, root_cam = _init_camera()

    views: list[tuple[float, float, torch.Tensor]] = []
    for ox in angles_x:
        for oy in angles_y:
            rgb = render_at_angles(gaussians, root_cam, pipeline, float(ox), float(oy))
            views.append((float(ox), float(oy), _to_cpu_image(rgb)))
    return views


def _axis_angles(lo: float, hi: float, k: int) -> np.ndarray:
    """``k`` angles for one orbit axis, from ``hi`` down to ``lo``."""
    if lo == -hi:
        return build_angle_grid(k, hi)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return np.linspace(hi, lo, k)


__all__ = [
    "FRONTAL_HEIGHT",
    "FRONTAL_WIDTH",
    "FRONTAL_RADIUS",
    "FRONTAL_FOVY",
    "DEFAULT_GRID_K",
    "DEFAULT_GRID_BOUNDARY",
    "build_angle_grid",
    "load_avatar",
    "render_at_angles",
    "render_frontal",
    "render_grid",
]
