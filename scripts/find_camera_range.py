#!/usr/bin/env python
"""Find the orbit_x / orbit_y range (radians) over which InsightFace still detects the avatar's face."""

import sys
from pathlib import Path

import numpy as np
import torch

from kent.config import GAUSSIAN_AVATARS_DIR

sys.path.append(str(GAUSSIAN_AVATARS_DIR))

from kent.models.base import load_insightface_detector
from kent.rendering.camera import PipelineConfig, render_single_frame
from kent.rendering.model import load_gaussians_with_accessory
from utils.viewer_utils import OrbitCamera


def sweep_axis(
    gaussians,
    root_cam: OrbitCamera,
    pipeline: PipelineConfig,
    detector,
    axis: str,
    min_angle: float = -1.5,
    max_angle: float = 1.5,
    step: float = 0.05,
) -> tuple[float, float]:
    """Sweep one camera axis; return (min, max) angle in radians with a detected face."""
    angles = np.arange(min_angle, max_angle + step, step)
    orbit_fn = {"x": root_cam.orbit_x, "y": root_cam.orbit_y, "z": root_cam.orbit_z}[axis]
    reset_fn = orbit_fn

    detected_angles: list[float] = []

    for angle in angles:
        orbit_fn(angle)

        with torch.no_grad():
            rgb = render_single_frame(gaussians, root_cam, pipeline)

        img_np = (np.clip(rgb.detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8)
        bboxes, kpss = detector.detect(img_np, max_num=1)
        face_found = kpss is not None and len(kpss) > 0

        reset_fn(-angle)

        status = "OK" if face_found else "--"
        print(f"  {axis} = {angle:+.3f} rad ({np.degrees(angle):+6.1f} deg): {status}")

        if face_found:
            detected_angles.append(float(angle))

    if not detected_angles:
        print(f"  WARNING: No face detected at any {axis}-axis angle!")
        return (0.0, 0.0)

    return (min(detected_angles), max(detected_angles))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Find valid camera angle range for face detection")
    parser.add_argument("--avatar-dir", type=Path, required=True)
    parser.add_argument("--min-angle", type=float, default=-1.5, help="Min sweep angle (rad)")
    parser.add_argument("--max-angle", type=float, default=1.5, help="Max sweep angle (rad)")
    parser.add_argument("--step", type=float, default=0.05, help="Angle step (rad)")
    args = parser.parse_args()

    print("Loading avatar...")
    gaussians, _ = load_gaussians_with_accessory(args.avatar_dir / "point_cloud.ply")

    pipeline = PipelineConfig(background_color=[1.0, 1.0, 1.0])
    root_cam = OrbitCamera(960, 540, r=1, fovy=20, convention="opencv")

    print("Loading face detector...")
    ctx_id = 0 if torch.cuda.is_available() else -1
    detector = load_insightface_detector(ctx_id)

    print(f"\nSweeping orbit_x (pitch): [{args.min_angle:.2f}, {args.max_angle:.2f}] rad")
    x_min, x_max = sweep_axis(
        gaussians, root_cam, pipeline, detector, "x",
        args.min_angle, args.max_angle, args.step,
    )

    print(f"\nSweeping orbit_y (yaw): [{args.min_angle:.2f}, {args.max_angle:.2f}] rad")
    y_min, y_max = sweep_axis(
        gaussians, root_cam, pipeline, detector, "y",
        args.min_angle, args.max_angle, args.step,
    )

    print("\n" + "=" * 60)
    print("Results (radians):")
    print(f"  orbit_x (pitch): [{x_min:+.3f}, {x_max:+.3f}] ({np.degrees(x_min):+.1f} to {np.degrees(x_max):+.1f} deg)")
    print(f"  orbit_y (yaw):   [{y_min:+.3f}, {y_max:+.3f}] ({np.degrees(y_min):+.1f} to {np.degrees(y_max):+.1f} deg)")
    print(f"\n  --camera-angles {x_min:.2f} {x_max:.2f} {y_min:.2f} {y_max:.2f} 0.0 0.0")
    print("=" * 60)


if __name__ == "__main__":
    main()
