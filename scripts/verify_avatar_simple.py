#!/usr/bin/env python
"""Single-view 1:1 verification: frontal avatar render vs one GT photo, at the model's threshold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import tyro
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from verify_avatar import (
    _IMAGE_EXTENSIONS,
    _ensure_ga_path,
    _init_camera,
    load_avatar,
    render_at_angles,
)

from kent.models import FaceNotDetectedError

console = Console()


def first_gallery_image(gt_dir: Path) -> Path:
    if not gt_dir.exists() or not gt_dir.is_dir():
        raise FileNotFoundError(f"GT image directory not found: {gt_dir}")
    paths = sorted(
        p for p in gt_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {gt_dir}")
    # Prefer the frontal NeRSemble camera (_08 / serial 222200037)
    frontal = [p for p in paths if p.stem.endswith("_08") or "222200037" in p.stem]
    if frontal:
        return frontal[0]
    # Otherwise the camera slot numerically nearest to 08
    return min(paths, key=lambda p: (abs(int(p.stem[-2:]) - 8) if p.stem[-2:].isdigit() else 99, p.name))


@dataclass
class VerifyAvatarSimpleConfig:
    gt_images: Path
    """Directory of GT identity images (jpg/png); one is used."""

    avatar_dir: Optional[Path] = None
    """Avatar directory with point_cloud.ply (required unless --render-image)."""

    render_image: Optional[Path] = None
    """Pre-rendered frontal image; skips avatar loading and rendering."""

    embedder: str = "adaface"
    """Face embedding model ('adaface', 'arcface', 'ir152', 'irse50', 'mobileface', 'facenet')."""

    embedder_variant: Optional[str] = None
    """Optional face embedding model variant (for example 'ir50')."""

    threshold: Optional[float] = None
    """Cosine similarity threshold; defaults to the model spec."""

    seed: int = 42
    """Random seed."""


def main() -> None:
    from kent.config import GAUSSIAN_AVATARS_DIR
    from kent.models import get_model_spec, get_verification_model
    from kent.utils import load_image_from_file, seed_experiment

    cfg = tyro.cli(VerifyAvatarSimpleConfig)
    if (cfg.avatar_dir is None) == (cfg.render_image is None):
        raise ValueError("Specify exactly one of --avatar-dir or --render-image.")
    _ensure_ga_path(GAUSSIAN_AVATARS_DIR)
    seed_experiment(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_spec = get_model_spec(cfg.embedder, cfg.embedder_variant)
    threshold = cfg.threshold if cfg.threshold is not None else model_spec.threshold
    if threshold is None:
        raise ValueError(
            f"No verification threshold configured for {model_spec.model_id}. "
            "Pass --threshold explicitly."
        )

    with console.status(f"Loading embedder [bold]{model_spec.model_id}[/bold]..."):
        embedder = get_verification_model(
            cfg.embedder, device=device, variant=cfg.embedder_variant
        )
    console.print(f"[green]✓[/green] Embedder loaded: [bold]{model_spec.model_id}[/bold]")

    gt_path = first_gallery_image(cfg.gt_images)
    console.print(f"[green]✓[/green] Gallery reference: [bold]{gt_path.name}[/bold]")

    gt_img = load_image_from_file(str(gt_path)).permute(1, 2, 0).to(device)
    with torch.no_grad():
        gt_emb = embedder(gt_img)

    if cfg.render_image is not None:
        if not cfg.render_image.exists():
            raise FileNotFoundError(f"Render image not found: {cfg.render_image}")
        avatar_label = str(cfg.render_image)
        acc_tag = "pre-rendered"
        img_hwc = load_image_from_file(str(cfg.render_image)).permute(1, 2, 0).to(device)
        console.print(f"[green]✓[/green] Loaded pre-rendered frontal: [bold]{cfg.render_image.name}[/bold]")
    else:
        with console.status(f"Loading avatar from [bold]{cfg.avatar_dir}[/bold]..."):
            gaussians, has_accessory = load_avatar(cfg.avatar_dir)
        avatar_label = str(cfg.avatar_dir)
        acc_tag = "with accessory" if has_accessory else "plain"
        console.print(f"[green]✓[/green] Avatar loaded [dim]({acc_tag})[/dim]")

        pipeline, root_cam = _init_camera()

        with console.status("Rendering frontal view..."):
            rgb = render_at_angles(gaussians, root_cam, pipeline, ox=0.0, oy=0.0)
        console.print("[green]✓[/green] Frontal view rendered")
        img_hwc = rgb.detach().clamp(0, 1).to(device)
    console.print()
    try:
        with torch.no_grad():
            adv_emb = embedder(img_hwc)
        cos_sim = float(torch.cosine_similarity(adv_emb, gt_emb, dim=1).item())
        face_detected = True
    except FaceNotDetectedError:
        cos_sim = float("nan")
        face_detected = False

    sim_str = "N/A" if not face_detected else f"{cos_sim:.4f}"
    console.print(Rule("[bold]Avatar Verification (single-view, 1:1)[/bold]", style="cyan"))
    console.print(f"  [bold]Avatar[/bold]     : {avatar_label} [dim]({acc_tag})[/dim]")
    console.print(f"  [bold]Reference[/bold]  : {gt_path}")
    console.print(f"  [bold]Embedder[/bold]   : {model_spec.model_id}")
    console.print(f"  [bold]Threshold[/bold]  : {threshold:.4f}")
    console.print(f"  [bold]Cosine sim[/bold] : {sim_str}")
    console.print()

    if not face_detected:
        console.print("  [yellow]⚠ No face detected in rendered frontal view[/yellow]")
        console.print(Panel("[yellow]N/A — face not detected (no recognition result)[/yellow]", expand=False))
    elif cos_sim > threshold:
        console.print(
            Panel(
                f"[bold green]✓  VERIFIES[/bold green]  ({cos_sim:.4f} > {threshold:.4f})",
                expand=False,
            )
        )
    else:
        console.print(
            Panel(
                f"[bold red]✗  FAILS verification[/bold red]  ({cos_sim:.4f} ≤ {threshold:.4f})",
                expand=False,
            )
        )


if __name__ == "__main__":
    main()
