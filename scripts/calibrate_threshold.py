#!/usr/bin/env python
"""Calibrate a face verification threshold (TAR@FAR, max accuracy, EER) on LFW pairs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from PIL import Image
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from kent.config import DATA_DIR
from kent.models import get_verification_model, list_verification_models

console = Console()

LFW_DIR = DATA_DIR / "lfw"
LFW_IMAGES_DIR = LFW_DIR / "lfw-deepfunneled" / "lfw-deepfunneled"


@dataclass
class Config:
    model: str = "adaface"
    """Face verification model name."""

    variant: str | None = None
    """Model variant (e.g. ir50, r50, vggface2); model default if omitted."""

    far: float = 1e-3
    """Target False Acceptance Rate."""

    device: str = "cuda"
    """Compute device: cuda or cpu."""

    pairs_split: str = "DevTest"
    """LFW split (DevTest or DevTrain); ignored with --full-dataset."""

    full_dataset: bool = False
    """Use the full LFW pairs.csv instead of a Dev split."""

    batch_size: int = 32
    """Images per forward pass."""

    lfw_dir: Path = LFW_DIR
    """Path to LFW dataset directory."""

    list_models: bool = False
    """Print available models and exit."""


def _image_path(lfw_images: Path, name: str, num: int) -> Path:
    return lfw_images / name / f"{name}_{num:04d}.jpg"


def load_pairs(lfw_dir: Path, split: str) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    images = lfw_dir / "lfw-deepfunneled" / "lfw-deepfunneled"

    match_file = lfw_dir / f"matchpairs{split}.csv"
    mismatch_file = lfw_dir / f"mismatchpairs{split}.csv"

    positives: list[tuple[Path, Path]] = []
    negatives: list[tuple[Path, Path]] = []

    with match_file.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            name, n1, n2 = parts[0], int(parts[1]), int(parts[2])
            p1, p2 = _image_path(images, name, n1), _image_path(images, name, n2)
            if p1.exists() and p2.exists():
                positives.append((p1, p2))

    with mismatch_file.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            name1, n1, name2, n2 = parts[0], int(parts[1]), parts[2], int(parts[3])
            p1, p2 = _image_path(images, name1, n1), _image_path(images, name2, n2)
            if p1.exists() and p2.exists():
                negatives.append((p1, p2))

    return positives, negatives


def load_full_pairs(lfw_dir: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Load all pairs from the LFW pairs.csv benchmark."""
    images = lfw_dir / "lfw-deepfunneled" / "lfw-deepfunneled"
    pairs_file = lfw_dir / "pairs.csv"

    positives: list[tuple[Path, Path]] = []
    negatives: list[tuple[Path, Path]] = []

    with pairs_file.open() as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            parts = [p for p in parts if p.strip()]  # drop empty trailing fields
            if len(parts) == 3:
                name, n1, n2 = parts[0], int(parts[1]), int(parts[2])
                p1, p2 = _image_path(images, name, n1), _image_path(images, name, n2)
                if p1.exists() and p2.exists():
                    positives.append((p1, p2))
            elif len(parts) == 4:
                name1, n1, name2, n2 = parts[0], int(parts[1]), parts[2], int(parts[3])
                p1, p2 = _image_path(images, name1, n1), _image_path(images, name2, n2)
                if p1.exists() and p2.exists():
                    negatives.append((p1, p2))

    return positives, negatives


def load_image_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)  # (H, W, 3)


def compute_similarities(
    embedder,
    pairs: list[tuple[Path, Path]],
    batch_size: int,
    label: str,
    progress: Progress,
) -> tuple[list[float], int]:
    all_paths = [p for pair in pairs for p in pair]
    embeddings: list[torch.Tensor | None] = []

    task = progress.add_task(f"[cyan]{label}", total=len(all_paths))
    for start in range(0, len(all_paths), batch_size):
        chunk = all_paths[start : start + batch_size]
        tensors = [load_image_tensor(p) for p in chunk]
        with torch.no_grad():
            batch_embs = embedder.embed_batch(tensors)
        embeddings.extend(batch_embs)
        progress.advance(task, len(chunk))

    similarities: list[float] = []
    skipped = 0
    for i, (e1, e2) in enumerate(zip(embeddings[::2], embeddings[1::2])):
        if e1 is None or e2 is None:
            skipped += 1
            continue
        similarities.append(torch.cosine_similarity(e1, e2, dim=1).item())

    return similarities, skipped


@dataclass
class ThresholdResult:
    method: str
    threshold: float
    tar: float
    far: float
    frr: float  # false rejection rate = 1 - TAR
    accuracy: float


def _sorted_thresholds(pos_sims: list[float], neg_sims: list[float]) -> np.ndarray:
    """All unique similarity values as candidate thresholds, descending."""
    return np.sort(np.unique(np.concatenate([pos_sims, neg_sims])))[::-1]


def compute_tar_at_far(
    pos_sims: list[float],
    neg_sims: list[float],
    target_far: float,
) -> ThresholdResult:
    """Lowest threshold with FAR <= target_far."""
    pos = np.array(pos_sims)
    neg = np.array(neg_sims)

    thresholds = _sorted_thresholds(pos_sims, neg_sims)
    threshold = float(thresholds[0])
    tar = float(np.mean(pos >= threshold))
    far = float(np.mean(neg >= threshold))

    for t in thresholds:
        f = float(np.mean(neg >= t))
        if f <= target_far:
            threshold, tar, far = float(t), float(np.mean(pos >= t)), f
        else:
            break

    frr = 1.0 - tar
    accuracy = float((np.sum(pos >= threshold) + np.sum(neg < threshold)) / (len(pos) + len(neg)))
    return ThresholdResult("TAR@FAR", threshold, tar, far, frr, accuracy)


def compute_max_accuracy(
    pos_sims: list[float],
    neg_sims: list[float],
) -> ThresholdResult:
    """Threshold that maximises (TP + TN) / (P + N)."""
    pos = np.array(pos_sims)
    neg = np.array(neg_sims)
    n_total = len(pos) + len(neg)

    best_threshold = 0.0
    best_acc = -1.0

    for t in _sorted_thresholds(pos_sims, neg_sims):
        acc = float((np.sum(pos >= t) + np.sum(neg < t)) / n_total)
        if acc > best_acc:
            best_acc = acc
            best_threshold = float(t)

    tar = float(np.mean(pos >= best_threshold))
    far = float(np.mean(neg >= best_threshold))
    return ThresholdResult("Max Accuracy", best_threshold, tar, far, 1.0 - tar, best_acc)


def compute_eer(
    pos_sims: list[float],
    neg_sims: list[float],
) -> ThresholdResult:
    """Threshold where FAR is closest to FRR."""
    pos = np.array(pos_sims)
    neg = np.array(neg_sims)

    best_threshold = 0.0
    best_diff = float("inf")

    for t in _sorted_thresholds(pos_sims, neg_sims):
        far = float(np.mean(neg >= t))
        frr = float(np.mean(pos < t))
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_threshold = float(t)

    tar = float(np.mean(pos >= best_threshold))
    far = float(np.mean(neg >= best_threshold))
    frr = 1.0 - tar
    _eer = (far + frr) / 2.0
    accuracy = float((np.sum(pos >= best_threshold) + np.sum(neg < best_threshold)) / (len(pos) + len(neg)))
    return ThresholdResult("EER", best_threshold, tar, far, frr, accuracy)


def main(cfg: Config) -> None:
    if cfg.list_models:
        table = Table("Model", "Variants", box=box.SIMPLE)
        for name, variants in list_verification_models().items():
            table.add_row(name, ", ".join(variants))
        console.print(table)
        return

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    split_label = "Full dataset (pairs.csv)" if cfg.full_dataset else cfg.pairs_split
    console.print(Panel(
        f"[bold]Model:[/bold] {cfg.model}  [bold]Variant:[/bold] {cfg.variant or 'default'}\n"
        f"[bold]Target FAR:[/bold] {cfg.far:.0e}  [bold]Split:[/bold] {split_label}  [bold]Device:[/bold] {device}",
        title="LFW Threshold Calibration",
    ))

    console.print("[dim]Loading LFW pairs...")
    if cfg.full_dataset:
        positives, negatives = load_full_pairs(cfg.lfw_dir)
    else:
        positives, negatives = load_pairs(cfg.lfw_dir, cfg.pairs_split)
    console.print(f"  Positive pairs: [green]{len(positives)}[/green]  Negative pairs: [red]{len(negatives)}[/red]")

    console.print("[dim]Loading model...")
    embedder = get_verification_model(cfg.model, device=device, variant=cfg.variant)
    console.print(f"  Loaded [bold]{embedder.spec.display_name}[/bold] ({embedder.spec.embedding_dim}D)")

    pos_sims: list[float]
    neg_sims: list[float]
    pos_skipped: int
    neg_skipped: int

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        pos_sims, pos_skipped = compute_similarities(embedder, positives, cfg.batch_size, "Positive pairs", progress)
        neg_sims, neg_skipped = compute_similarities(embedder, negatives, cfg.batch_size, "Negative pairs", progress)

    if pos_skipped:
        console.print(f"  [yellow]Skipped {pos_skipped} positive pairs (face not detected)")
    if neg_skipped:
        console.print(f"  [yellow]Skipped {neg_skipped} negative pairs (face not detected)")

    if not pos_sims or not neg_sims:
        console.print("[red]Not enough similarities computed. Aborting.")
        sys.exit(1)

    result_tar_far = compute_tar_at_far(pos_sims, neg_sims, cfg.far)
    result_max_acc = compute_max_accuracy(pos_sims, neg_sims)
    result_eer     = compute_eer(pos_sims, neg_sims)

    stats = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    stats.add_column(style="dim")
    stats.add_column(justify="right")
    stats.add_row("Model", f"[bold]{embedder.spec.display_name}[/bold] ({embedder.spec.variant})")
    stats.add_row("Positive pairs", str(len(pos_sims)))
    stats.add_row("Negative pairs", str(len(neg_sims)))
    stats.add_row("Positive sim (mean ± std)", f"{np.mean(pos_sims):.4f} ± {np.std(pos_sims):.4f}")
    stats.add_row("Negative sim (mean ± std)", f"{np.mean(neg_sims):.4f} ± {np.std(neg_sims):.4f}")
    console.print(stats)

    table = Table(box=box.ROUNDED, title="Threshold Calibration Results")
    table.add_column("Method", style="bold", min_width=18)
    table.add_column("Threshold", justify="right")
    table.add_column("TAR", justify="right")
    table.add_column("FAR", justify="right")
    table.add_column("FRR", justify="right")
    table.add_column("Accuracy", justify="right")

    def _row(r: ThresholdResult, highlight: bool = False) -> None:
        style = "bold green" if highlight else ""
        table.add_row(
            f"[{style}]{r.method}[/{style}]" if style else r.method,
            f"[{style}]{r.threshold:.6f}[/{style}]" if style else f"{r.threshold:.6f}",
            f"{r.tar:.4f}",
            f"{r.far:.4f}",
            f"{r.frr:.4f}",
            f"{r.accuracy:.4f}",
        )

    _row(ThresholdResult(f"TAR@FAR≤{cfg.far:.0e}", result_tar_far.threshold, result_tar_far.tar, result_tar_far.far, result_tar_far.frr, result_tar_far.accuracy))
    _row(result_max_acc, highlight=True)
    _row(result_eer)

    console.print(table)
    console.print(
        f"  [dim]TAR@FAR:[/dim] {result_tar_far.threshold:.6f}"
        f"  [dim]MaxAcc:[/dim] [bold green]{result_max_acc.threshold:.6f}[/bold green]"
        f"  [dim]EER:[/dim] {result_eer.threshold:.6f}"
        f"  [dim](EER={((result_eer.far + result_eer.frr) / 2):.4f})[/dim]\n"
    )


if __name__ == "__main__":
    main(tyro.cli(Config))
