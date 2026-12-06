#!/usr/bin/env python
"""Render an avatar over a camera-angle grid and score it against GT face embeddings."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from kent.models import FaceNotDetectedError, FaceVerificationError

console = Console()


def build_angle_grid(n: int, angle_range: float) -> np.ndarray:
    """Return `n` evenly-spaced angles from +angle_range down to -angle_range."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return np.linspace(angle_range, -angle_range, n)


def compute_max_similarity(
    query_emb: torch.Tensor,
    gt_embs: list[torch.Tensor],
) -> float:
    """Max cosine similarity between query_emb and any embedding in gt_embs."""
    if len(gt_embs) == 0:
        raise ValueError("gt_embs must not be empty")

    sims = [
        torch.cosine_similarity(query_emb, gt_emb, dim=1).item()
        for gt_emb in gt_embs
    ]
    return float(max(sims))


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_gt_embeddings(
    gt_dir: Path,
    embedder,
    device: torch.device,
) -> list[torch.Tensor]:
    """Embed every image in gt_dir, skipping images with no detectable face."""
    if not gt_dir.exists() or not gt_dir.is_dir():
        raise FileNotFoundError(f"GT image directory not found: {gt_dir}")

    paths = [
        path for path in sorted(gt_dir.iterdir()) if path.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    if not paths:
        raise FileNotFoundError(f"No images found in {gt_dir}")

    from kent.utils import load_image_from_file

    embeddings: list[torch.Tensor] = []
    for path in paths:
        try:
            img = load_image_from_file(str(path))
            img = img.permute(1, 2, 0).to(device)
            with torch.no_grad():
                emb = embedder(img)
            embeddings.append(emb)
        except FaceVerificationError:
            pass

    if not embeddings:
        raise RuntimeError(
            f"No faces detected in any image under {gt_dir}. "
            "Check that the directory contains valid face images."
        )
    return embeddings


def load_avatar(avatar_dir: Path):
    """Load avatar_dir/point_cloud.ply as avatar+accessory, else as a plain avatar.

    Returns (gaussians, has_accessory).
    """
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
    height: int = 540,
    width: int = 960,
    radius: float = 1.0,
    fovy: float = 20.0,
):
    """Initialise PipelineConfig + OrbitCamera (white background)."""
    from kent.config import GAUSSIAN_AVATARS_DIR
    from kent.rendering.camera import PipelineConfig

    _ensure_ga_path(GAUSSIAN_AVATARS_DIR)
    from utils.viewer_utils import OrbitCamera

    pipeline = PipelineConfig(background_color=[1.0, 1.0, 1.0])
    root_cam = OrbitCamera(width, height, r=int(radius), fovy=int(fovy), convention="opencv")
    return pipeline, root_cam


def render_at_angles(gaussians, root_cam, pipeline, ox: float, oy: float) -> torch.Tensor:
    """Render one frame at orbit (ox, oy) and restore the camera."""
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


def render_verification_grid(
    gaussians,
    root_cam,
    pipeline,
    angles_x: np.ndarray,
    angles_y: np.ndarray,
    embedder,
    gt_embs: list[torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Render every (ox, oy) pair and compute its max GT similarity."""
    n_x, n_y = len(angles_x), len(angles_y)
    sims = np.zeros((n_x, n_y), dtype=np.float32)
    grid_imgs: list[list[np.ndarray]] = []

    for i, ox in enumerate(angles_x):
        row_imgs: list[np.ndarray] = []
        for j, oy in enumerate(angles_y):
            rgb = render_at_angles(gaussians, root_cam, pipeline, float(ox), float(oy))
            img_np = rgb.detach().cpu().numpy().clip(0, 1)
            row_imgs.append(img_np)

            try:
                img_t = torch.from_numpy(img_np).to(device)
                with torch.no_grad():
                    emb = embedder(img_t)
                sims[i, j] = compute_max_similarity(emb, gt_embs)
            except FaceNotDetectedError:
                sims[i, j] = np.nan  # no detection: excluded from stats

        grid_imgs.append(row_imgs)

    return sims, grid_imgs


def print_results(
    sims: np.ndarray,
    angles_x: np.ndarray,
    angles_y: np.ndarray,
    threshold: float,
    avatar_label: str,
    gt_label: str,
    n_gt_valid: int,
    has_accessory: bool,
) -> None:
    """Print verification summary and similarity grid to terminal."""
    acc_tag = "with accessory" if has_accessory else "plain"

    console.print(Rule("[bold]Avatar Verification[/bold]", style="cyan"))
    console.print(f"  [bold]Avatar[/bold]     : {avatar_label} [dim]({acc_tag})[/dim]")
    console.print(f"  [bold]GT[/bold]         : {gt_label} [dim]({n_gt_valid} valid embeddings)[/dim]")
    console.print(
        f"  [bold]Grid[/bold]       : {len(angles_x)}×{len(angles_y)}  |  "
        f"angle_range ±{abs(float(angles_x[0])):.2f}"
    )
    console.print(f"  [bold]Threshold[/bold]  : {threshold:.4f}")
    console.print()

    table = Table(
        box=box.SIMPLE_HEAD,
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("ox \\ oy", justify="right", style="bold cyan", no_wrap=True)
    table.add_column("", no_wrap=True, min_width=1, max_width=1)
    for oy in angles_y:
        table.add_column(f"{float(oy):+.2f}", justify="right", no_wrap=True)

    for i, ox in enumerate(angles_x):
        cells: list[str] = [f"[bold cyan]{float(ox):+.2f}[/bold cyan]", "[dim]│[/dim]"]
        for j in range(len(angles_y)):
            val = float(sims[i, j])
            if np.isnan(val):
                cells.append("[dim]N/A[/dim]")
            else:
                color = "green" if val > threshold else "red"
                cells.append(f"[{color}]{val:.2f}[/{color}]")
        table.add_row(*cells)

    console.print(table)

    valid = sims[~np.isnan(sims)]
    n_total = sims.size
    n_na = int(np.isnan(sims).sum())
    n_eval = valid.size

    if n_eval == 0:
        console.print(f"  [yellow]All {n_total} views N/A (no face detected) — no recognition result[/yellow]")
        console.print()
        console.print(Panel("[yellow]N/A — face never detected[/yellow]", expand=False))
        return

    n_pass = int((valid > threshold).sum())
    console.print(
        f"  min=[bold]{valid.min():.4f}[/bold]  "
        f"mean=[bold]{valid.mean():.4f}[/bold]  "
        f"std=[bold]{valid.std():.4f}[/bold]  "
        f"max=[bold]{valid.max():.4f}[/bold]  |  "
        f"pass [bold]{n_pass}/{n_eval}[/bold] ({n_pass / n_eval:.1%})"
        + (f"  |  N/A [bold]{n_na}/{n_total}[/bold]" if n_na else "")
    )
    console.print()

    if n_pass > 0:
        console.print(Panel("[bold green]✓  VERIFIES[/bold green]", expand=False))
    else:
        console.print(Panel("[bold red]✗  FAILS verification[/bold red]", expand=False))


def _crop_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h > w:
        crop = (h - w) // 2
        return img[crop : crop + w, :]
    crop = (w - h) // 2
    return img[:, crop : crop + h]


def plot_grid(
    sims: np.ndarray,
    grid_imgs: list[list[np.ndarray]],
    angles_x: np.ndarray,
    angles_y: np.ndarray,
    threshold: float,
    output_dir: Optional[Path],
) -> None:
    """Plot the rendered grid with a pass/fail border per view."""
    import matplotlib.pyplot as plt
    from matplotlib import patches

    n_x, n_y = len(angles_x), len(angles_y)
    fig = plt.figure(figsize=(n_y * 1.8, n_x * 1.8))

    for i in range(n_x):
        for j in range(n_y):
            ax = fig.add_subplot(n_x, n_y, i * n_y + j + 1)
            img = _crop_to_square(grid_imgs[i][j])

            border_color = "green" if sims[i, j] > threshold else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(4)

            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.02,
                0.02,
                f"{sims[i, j]:.2f}",
                transform=ax.transAxes,
                fontsize=7,
                color="white",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="black", alpha=0.5),
            )

    fig.legend(
        handles=[
            patches.Patch(facecolor="green", label="Passed"),
            patches.Patch(facecolor="red", label="Failed"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        fontsize=11,
    )

    n_pass = int((sims > threshold).sum())
    n_total = sims.size
    plt.suptitle(
        f"Verification Grid  |  threshold={threshold:.4f}  |  "
        f"pass {n_pass}/{n_total} ({n_pass / n_total:.1%})",
        fontsize=12,
        fontweight="bold",
    )
    plt.subplots_adjust(wspace=0.05, hspace=0.05)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig_path = output_dir / "verification_grid.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        console.print(f"[green]✓[/green] Figure saved to [bold]{fig_path}[/bold]")
    else:
        plt.show()

    plt.close(fig)


@dataclass
class VerifyAvatarConfig:
    avatar_dir: Path
    """Path to avatar directory containing point_cloud.ply."""

    gt_images: Path
    """Directory of ground-truth identity images (jpg/png)."""

    threshold: Optional[float] = None
    """Cosine similarity threshold for verification. Defaults to the selected model spec."""

    embedder: str = "adaface"
    """Face embedding model ('adaface', 'arcface', 'ir152', 'irse50', 'mobileface', 'facenet')."""

    embedder_variant: Optional[str] = None
    """Optional face embedding model variant (for example 'ir50')."""

    n_grid: int = 7
    """Grid size: renders n_grid x n_grid views."""

    angle_range: float = 0.4
    """Half-range for orbit_x and orbit_y angles (±angle_range)."""

    plot: bool = False
    """Generate grid figure (saved to output_dir if set, else shown)."""

    output_dir: Optional[Path] = None
    """Directory to save figure when --plot is set."""

    seed: int = 42
    """Random seed."""


def main() -> None:
    from kent.config import GAUSSIAN_AVATARS_DIR
    from kent.models import get_model_spec, get_verification_model
    from kent.utils import seed_experiment

    cfg = tyro.cli(VerifyAvatarConfig)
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

    model_label = model_spec.model_id
    with console.status(f"Loading embedder [bold]{model_label}[/bold]..."):
        embedder = get_verification_model(cfg.embedder, device=device, variant=cfg.embedder_variant)
    console.print(f"[green]✓[/green] Embedder loaded: [bold]{model_label}[/bold]")

    with console.status(f"Loading GT embeddings from [bold]{cfg.gt_images}[/bold]..."):
        gt_embs = load_gt_embeddings(cfg.gt_images, embedder, device)
    console.print(f"[green]✓[/green] GT embeddings: [bold]{len(gt_embs)}[/bold] valid")

    with console.status(f"Loading avatar from [bold]{cfg.avatar_dir}[/bold]..."):
        gaussians, has_accessory = load_avatar(cfg.avatar_dir)
    acc_tag = "with accessory" if has_accessory else "plain"
    console.print(f"[green]✓[/green] Avatar loaded [dim]({acc_tag})[/dim]")
    console.print()

    pipeline, root_cam = _init_camera()

    angles_x = build_angle_grid(cfg.n_grid, cfg.angle_range)
    angles_y = build_angle_grid(cfg.n_grid, cfg.angle_range)

    with console.status(f"Rendering [bold]{cfg.n_grid}×{cfg.n_grid}[/bold] grid..."):
        sims, grid_imgs = render_verification_grid(
        gaussians,
        root_cam,
        pipeline,
        angles_x,
        angles_y,
        embedder,
        gt_embs,
        device,
    )
    console.print("[green]✓[/green] Rendering complete")
    console.print()

    print_results(
        sims,
        angles_x,
        angles_y,
        threshold=threshold,
        avatar_label=str(cfg.avatar_dir),
        gt_label=str(cfg.gt_images),
        n_gt_valid=len(gt_embs),
        has_accessory=has_accessory,
    )

    if cfg.plot:
        plot_grid(
            sims,
            grid_imgs,
            angles_x,
            angles_y,
            threshold,
            cfg.output_dir,
        )


if __name__ == "__main__":
    main()
