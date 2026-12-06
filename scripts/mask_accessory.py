#!/usr/bin/env python
"""Run KENT on accessory Gaussians.

Example:
    uv run python scripts/mask_accessory.py \
        --config config/mask/dodge.yaml \
        --avatar-dir datasets/AvatarsAccesorized/glasses/avatars/306
"""

import argparse
import gc
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Tuple

import torch
import tyro
import yaml
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from kent.attack.fr_ensemble import FREnsembleConfig

console = Console()


def _yaml_to_cli_args(data: dict, prefix: str = "") -> list[str]:
    """Flatten a YAML dict into tyro CLI args."""
    args = []
    for key, value in data.items():
        if value is None:
            continue
        if not isinstance(key, str):
            continue
        full_key = f"{prefix}.{key}" if prefix else key
        cli_key = "--" + full_key.replace("_", "-")
        if isinstance(value, dict):
            args.extend(_yaml_to_cli_args(value, prefix=full_key))
        elif isinstance(value, bool):
            if value:
                args.append(cli_key)
            else:
                # tyro negation form: --parent.no-field
                dash_key = full_key.replace("_", "-")
                prefix, _, leaf = dash_key.rpartition(".")
                no_flag = f"--{prefix}.no-{leaf}" if prefix else f"--no-{leaf}"
                args.append(no_flag)
        elif isinstance(value, list):
            args.extend([cli_key] + [str(v) for v in value])
        else:
            args.extend([cli_key, str(value)])
    return args


@dataclass
class MaskAccessoryConfig:
    """Configuration for adversarial accessory masking."""

    avatar_dir: Optional[Path] = None
    """Combined avatar+accessory directory. Required unless --subject-ids is used."""

    embedders: Tuple[str, ...] = ("adaface",)
    """Face embedding model keys (single model or ensemble):
    ('adaface',) or ('arcface:r50', 'adaface')"""

    k_angles: int = 5
    """Number of camera views to sample for similarity aggregation"""

    aggregation: str = "mean"
    """How to aggregate similarities ('mean', 'max', 'min', 'median')"""

    camera_angles: Optional[Tuple[float, float, float, float, float, float]] = None
    """Camera angle ranges: (x_min, x_max, y_min, y_max, z_min, z_max)"""

    camera_sampling: str = "gaussian"
    """Camera angle sampling ('uniform' or 'gaussian'; gaussian is biased toward the center of the range)."""

    camera_angle_std_scale: float = 0.5
    """Std of gaussian camera sampling as a fraction of the range width."""

    coverage_fraction: float = 0.0
    """Fraction of the k_angles views per step drawn over the whole angle range; the rest follow camera_sampling (0 = off)."""

    coverage_edge_beta: float = 0.0
    """Shape of the coverage views: 0 = uniform over the range; >0 = Beta(b,b), edge-biased for b<1."""

    anchor_sampling: str = "grid"
    """Sampling of the fixed anchor pose set ('grid', 'uniform' or 'gaussian'); 'grid' is a deterministic lattice over camera_angles."""

    anchor_mode: str = "exact"
    """'exact' renders each view's CLIP/VGG reference at the sampled pose; 'lattice' draws views from the precomputed anchor-pose lattice (KENT only)."""

    seed: int = 42
    """Random seed"""

    output_name: str = "KENT"
    """Base name for output directory (ignored when output_dir is set)"""

    output_dir: Optional[Path] = None
    """Explicit run output directory, used as given. Default: datasets/seed<N>/<output_name>_<embedder_tag>/<style_subdir>."""

    gt_dir: Optional[Path] = None
    """Root of the GT identity gallery (<gt_dir>/<subject>/*.png) used for the FR reference. Default: datasets/Avatars/images."""

    subject_id: Optional[str] = None
    """Subject ID for GT lookup. Default: inferred from avatar_dir."""

    subject_ids: Optional[Tuple[str, ...]] = None
    """Batch mode: run these subjects in one process, sharing the FR ensemble, CLIP and VGG models. Requires --avatars-root; subject S is read from <avatars_root>/<S>."""

    avatars_root: Optional[Path] = None
    """Batch mode: directory containing <subject>/point_cloud.ply for each subject. Required with --subject-ids."""

    optimize_target: Tuple[str, ...] = ("dc", "ac")
    """Accessory parameters to optimize: any of position, dc, ac, scale, rotation, opacity ('all' selects all of them). Also accepts 'offset', a single translation shared by all accessory Gaussians (not part of 'all'). (KENT only)"""

    random_init_accessory: bool = False
    """Randomize the accessory base color (DC) at init. (KENT only)"""

    fr_smooth_steps: int = 0
    """Graph heat-diffusion steps applied to the FR gradient over the accessory kNN graph (0 = off). (KENT only)"""

    fr_smooth_alpha: float = 0.5
    """Diffusion rate per step, in [0,1). (KENT only)"""

    fr_smooth_knn: int = 8
    """k of the kNN graph used for FR-gradient smoothing. (KENT only)"""

    deform_smooth_steps: int = 0
    """Graph heat-diffusion hops applied each step to the accumulated position and log-scale deformation (0 = off). (KENT only)"""

    deform_smooth_alpha: float = 0.5
    """Diffusion rate per hop, in [0,1). (KENT only)"""

    scale_barrier_weight: float = 0.0
    """Weight of the scale-outlier barrier (0 = off). Penalizes splats whose log-scale exceeds the field median by more than scale_barrier_band. (KENT only)"""

    scale_barrier_band: float = 3.69
    """Free band of the scale barrier in natural-log units of the linear scale ratio to the field median (3.69 is about 40x). (KENT only)"""

    lambda_tv: float = 0.0
    """Weight of the graph total-variation regularizer over the accessory kNN graph (0 = off). Its gradient is joint-normalized before scaling. (KENT only)"""

    tv_knn: int = 8
    """k for the accessory Gaussian kNN graph used by the TV regularizer (lambda_tv). (KENT only)"""

    lr_scale: float = 0.005
    """Learning rate for accessory scale. (KENT only)"""

    lr_rotation: float = 0.001
    """Learning rate for accessory rotation. (KENT only)"""

    lr_opacity: float = 0.05
    """Learning rate for accessory opacity. (KENT only)"""

    iterations: int = 1000
    """Number of optimization iterations (KENT only)"""

    lr_position: float = 0.0001
    """Initial learning rate for position optimization (KENT only)"""

    lr_offset: float = 0.002
    """Learning rate for the shared translation (optimize_target includes 'offset'). (KENT only)"""

    lr_position_final: float = 1e-6
    """Final position learning rate; exponentially decayed from lr_position over `iterations` steps. Set equal to lr_position to disable decay."""

    lr_color: float = 0.01
    """Learning rate for color/SH optimization (KENT only)"""

    lr_ac: Optional[float] = None
    """Learning rate for the higher-order (AC) SH coefficients. Default: lr_color / 20. (KENT only)"""

    epsilon_color: Optional[float] = None
    """L-inf bound on the SH perturbation. None = unconstrained (KENT only)"""

    epsilon_scale: Optional[float] = None
    """Maximum per-axis splat scale as a linear ratio to its initial size (e.g. 3.0). None = uncapped. (KENT only)"""

    style_prompt: Optional[str] = None
    """CLIP style prompt (e.g., 'Fire', 'Mosaic'). Enables CLIP style transfer (KENT only)"""

    style_image: Optional[Path] = None
    """Path to style reference image. Alternative to style_prompt (KENT only)"""

    clip_anchor_image: Optional[Path] = None
    """External CLIP source-anchor image, used when n_anchor_poses=0."""

    object_prompt: str = "accessory"
    """Bare noun phrase for the accessory class (e.g. "glasses", "hat"); wrapped in prompt templates, so no articles or full sentences. (KENT only)"""

    lambda_fr: float = 1.0
    """Face recognition loss weight (KENT only)"""

    lambda_style: float = 1.0
    """Weight of the style term (CLIP dir + patch) after joint gradient normalization; 0 disables it. (KENT only)"""

    lambda_clip_dir: float = 5.0
    """Mix weight of the CLIP directional loss; only the ratio to lambda_clip_patch matters. (KENT only)"""

    lambda_clip_patch: float = 90.0
    """Mix weight of the CLIP patch loss; only the ratio to lambda_clip_dir matters. (KENT only)"""

    num_crops: int = 32
    """Random crops per view for the CLIP patch loss. (KENT, style runs only)"""

    patch_checkpoint: bool = True
    """Gradient-checkpoint the patch-crop encoder (saves VRAM; numerically identical). (KENT, style runs only)"""

    pull_calib_start: int = 5
    pull_calib_end: int = 20
    """Pull-scaling calibration window [start, end) in steps: each term's baseline is its mean smoothed pull over the window; the scale factor is 1.0 until `end`."""

    pull_ema_alpha: float = 0.9
    """EMA smoothing of each term's raw pull; 0 = raw."""

    n_anchor_poses: int = 32
    """Number of fixed poses pre-rendered for per-view CLIP/VGG anchors (KENT, style runs only)."""

    lambda_vgg: float = 0.8
    """Weight of the VGG content-preservation term; 0 disables it. (KENT only)"""

    fr_ensemble: FREnsembleConfig = field(default_factory=FREnsembleConfig)
    """FR surrogate ensemble configuration"""

    show_preview: bool = False
    """Show live matplotlib window with frontal render and per-surrogate similarities (KENT only)"""

    preview_every: int = 10
    """Log per-surrogate similarities to console (and update window if show_preview) every N steps (KENT only)"""

    monitor_every: int = 0
    """Append per-step diagnostics (raw gradient norms, per-surrogate FR loss and similarity, style and VGG losses) to <run_dir>/avatars/<subject>/monitor.jsonl every N steps (0 = off). (KENT only)"""

    checkpoint_every: int = 0
    """Save an intermediate checkpoint every N optimization steps. 0 disables periodic checkpointing."""

    checkpoint_steps: Tuple[int, ...] = ()
    """Explicit optimization steps to snapshot (for example: 25 50 100 200 300 500)."""

    impersonation_target_image: Optional[Path] = None
    """Target identity image for impersonation. When set, optimizes toward this identity
    instead of pushing away from source (KENT only)."""

    synthetic_impersonation_target: Optional[str] = None
    """Synthetic impersonation target type (KENT only).
    'anti_source': use negated source embedding per surrogate as target (maximally repulsive).
    'centroid': use mean embedding of target_identity_images per surrogate as target.
    Mutually exclusive with impersonation_target_image."""

    target_identity_images: Optional[Tuple[Path, ...]] = None
    """Multiple identity images for centroid-mode impersonation (KENT only).
    Required when synthetic_impersonation_target='centroid'."""

    input_diversity: bool = False
    """Apply random input augmentations (resize+pad, Gaussian blur, brightness jitter)
    before each FR forward pass during optimization to improve black-box transfer (KENT only)."""



def main(cfg: MaskAccessoryConfig) -> None:

    if len(cfg.embedders) == 0:
        raise ValueError("embedders must contain at least one model key.")

    embedder_keys = tuple(cfg.embedders)

    from kent.attack.clip_masker import KENT

    fr_cfg = replace(cfg.fr_ensemble, surrogate_keys=embedder_keys)

    # Subject/avatar work list: batch (--subject-ids) or single (--avatar-dir).
    if cfg.subject_ids:
        if cfg.avatars_root is None:
            raise ValueError("--subject-ids requires --avatars-root (<avatars_root>/<subject>).")
        subjects: list[Optional[str]] = list(cfg.subject_ids)
        avatar_dirs = [Path(cfg.avatars_root) / str(s) for s in cfg.subject_ids]
        batch = True
    else:
        if cfg.avatar_dir is None:
            raise ValueError(
                "provide --avatar-dir (single subject) or --subject-ids + --avatars-root (batch)."
            )
        subjects = [cfg.subject_id]  # may be None -> inferred from avatar_dir
        avatar_dirs = [Path(cfg.avatar_dir)]
        batch = False

    console.print(Rule("[bold]KENT — CLIP-Guided Adversarial Masking[/bold]", style="cyan"))
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column(style="bold dim", no_wrap=True)
    table.add_column()
    if batch:
        table.add_row("Avatars root", f"{cfg.avatars_root}  [dim]({len(subjects)} subjects, shared models)[/dim]")
        table.add_row("Subjects", "  ".join(str(s) for s in subjects))
    else:
        table.add_row("Avatar", str(cfg.avatar_dir))
    table.add_row("Embedders", "  ".join(embedder_keys))
    table.add_row("Optimize", "  ".join(cfg.optimize_target))
    _targets_lc = {t.lower() for t in cfg.optimize_target}
    if ({"dc", "ac", "all"} & _targets_lc) and cfg.epsilon_color is not None:
        table.add_row("ε color", str(cfg.epsilon_color))
    table.add_row("Iterations", str(cfg.iterations))
    if cfg.impersonation_target_image:
        table.add_row("FR objective", f"impersonation → [bold]{cfg.impersonation_target_image.name}[/bold]")
    elif cfg.synthetic_impersonation_target == "anti_source":
        table.add_row("FR objective", "impersonation → [bold]anti_source[/bold]  [dim](synthetic)[/dim]")
    elif cfg.synthetic_impersonation_target == "centroid":
        n = len(cfg.target_identity_images) if cfg.target_identity_images else 0
        table.add_row("FR objective", f"impersonation → [bold]centroid[/bold]  [dim](synthetic, {n} images)[/dim]")
    else:
        table.add_row("FR objective", "dodging (push away from source)")
    table.add_row("Input diversity", "[bold]on[/bold]" if cfg.input_diversity else "[dim]off[/dim]")
    if cfg.style_prompt:
        table.add_row("Style", f"[italic]{cfg.style_prompt}[/italic]  [dim](prompt)[/dim]")
    elif cfg.style_image:
        table.add_row("Style", f"{cfg.style_image}  [dim](image)[/dim]")
    else:
        table.add_row("Style", "[dim]disabled[/dim]")
    if cfg.clip_anchor_image is not None:
        table.add_row("CLIP anchor", str(cfg.clip_anchor_image))
    table.add_row("λ FR / style / VGG", f"{cfg.lambda_fr}  /  {cfg.lambda_style}  /  {cfg.lambda_vgg}")
    if cfg.style_prompt or cfg.style_image:
        table.add_row("style mix (dir:patch)", f"{cfg.lambda_clip_dir} : {cfg.lambda_clip_patch}")
    debug_tag = "  [yellow](debug)[/yellow]" if fr_cfg.debug else ""
    mode = "ensemble" if len(embedder_keys) > 1 else "single"
    table.add_row("FR suite", f"{mode} ({len(embedder_keys)} model{'s' if len(embedder_keys) != 1 else ''}){debug_tag}")
    preview_label = f"every {cfg.preview_every} steps" if cfg.show_preview else f"every {cfg.preview_every} steps  [dim](console only)[/dim]"
    table.add_row("Preview", preview_label)
    if cfg.checkpoint_every > 0 or cfg.checkpoint_steps:
        ckpt_label = (
            f"every {cfg.checkpoint_every} steps"
            if cfg.checkpoint_every > 0
            else "disabled"
        )
        if cfg.checkpoint_steps:
            ckpt_label = (
                f"{ckpt_label}; explicit="
                + ",".join(str(step) for step in cfg.checkpoint_steps)
            )
        table.add_row("Checkpoints", ckpt_label)
    cam_label = f"{cfg.camera_sampling}, std_scale={cfg.camera_angle_std_scale}, k={cfg.k_angles}"
    table.add_row("Camera", cam_label)
    table.add_row("Anchor sampling", cfg.anchor_sampling)
    table.add_row("Seed", str(cfg.seed))
    console.print(table)

    # Batch mode builds the subject-independent models once and reuses them.
    shared_models = None
    if batch:
        # lattice anchor renders happen before the per-subject RNG restore, so batch mode requires exact.
        if cfg.anchor_mode == "lattice":
            raise ValueError(
                "--anchor-mode lattice is not supported in batch (--subject-ids) mode: its "
                "anchor renders fall between the shared model builds and the per-subject RNG "
                "restore, so per-subject results may not be bit-identical to the single-subject "
                "path. Use --anchor-mode exact (the default) for batch runs."
            )
        shared_models = KENT.build_shared_models(
            embedder_keys=embedder_keys,
            fr_ensemble_config=fr_cfg,
            seed=cfg.seed,
            style_prompt=cfg.style_prompt,
            style_image=str(cfg.style_image) if cfg.style_image else None,
            object_prompt=cfg.object_prompt,
            num_crops=cfg.num_crops,
            patch_checkpoint=cfg.patch_checkpoint,
        )

    def _make_attacker(avatar_dir: Path, subject_id: Optional[str]) -> "KENT":
        return KENT(
            embedder_keys=embedder_keys,
            avatar_dir=avatar_dir,
            shared_models=shared_models,
            camera_boundary_angles=cfg.camera_angles,
            angle_aggregation=cfg.aggregation,
            k_angles=cfg.k_angles,
            camera_sampling=cfg.camera_sampling,
            camera_angle_std_scale=cfg.camera_angle_std_scale,
            coverage_fraction=cfg.coverage_fraction,
            coverage_edge_beta=cfg.coverage_edge_beta,
            anchor_sampling=cfg.anchor_sampling,
            anchor_mode=cfg.anchor_mode,
            seed=cfg.seed,
            output_name=cfg.output_name,
            output_dir=cfg.output_dir,
            gt_dir=cfg.gt_dir,
            subject_id=subject_id,
            optimize_target=cfg.optimize_target,
            random_init_accessory=cfg.random_init_accessory,
            fr_smooth_steps=cfg.fr_smooth_steps,
            fr_smooth_alpha=cfg.fr_smooth_alpha,
            fr_smooth_knn=cfg.fr_smooth_knn,
            deform_smooth_steps=cfg.deform_smooth_steps,
            deform_smooth_alpha=cfg.deform_smooth_alpha,
            scale_barrier_weight=cfg.scale_barrier_weight,
            scale_barrier_band=cfg.scale_barrier_band,
            lambda_tv=cfg.lambda_tv,
            tv_knn=cfg.tv_knn,
            lr_scale=cfg.lr_scale,
            lr_rotation=cfg.lr_rotation,
            lr_opacity=cfg.lr_opacity,
            iterations=cfg.iterations,
            lr_position=cfg.lr_position,
            lr_offset=cfg.lr_offset,
            lr_position_final=cfg.lr_position_final,
            lr_color=cfg.lr_color,
            lr_ac=cfg.lr_ac,
            epsilon_color=cfg.epsilon_color,
            epsilon_scale=cfg.epsilon_scale,
            style_prompt=cfg.style_prompt,
            style_image=str(cfg.style_image) if cfg.style_image else None,
            clip_anchor_image=str(cfg.clip_anchor_image) if cfg.clip_anchor_image else None,
            object_prompt=cfg.object_prompt,
            lambda_fr=cfg.lambda_fr,
            lambda_clip_dir=cfg.lambda_clip_dir,
            lambda_clip_patch=cfg.lambda_clip_patch,
            lambda_style=cfg.lambda_style,
            num_crops=cfg.num_crops,
            patch_checkpoint=cfg.patch_checkpoint,
            pull_calib_start=cfg.pull_calib_start,
            pull_calib_end=cfg.pull_calib_end,
            pull_ema_alpha=cfg.pull_ema_alpha,
            n_anchor_poses=cfg.n_anchor_poses,
            lambda_vgg=cfg.lambda_vgg,
            fr_ensemble_config=fr_cfg,
            target_identity_image=cfg.impersonation_target_image,
            synthetic_impersonation_target=cfg.synthetic_impersonation_target,
            target_identity_images=list(cfg.target_identity_images) if cfg.target_identity_images else None,
            input_diversity=cfg.input_diversity,
            show_preview=cfg.show_preview,
            preview_every=cfg.preview_every,
            checkpoint_every=cfg.checkpoint_every,
            checkpoint_steps=cfg.checkpoint_steps,
            monitor_every=cfg.monitor_every,
        )

    n = len(subjects)
    failed: list[Optional[str]] = []
    for i, (avatar_dir, subject_id) in enumerate(zip(avatar_dirs, subjects), 1):
        if batch:
            console.print(
                Rule(f"[bold]subject {subject_id}[/bold]  [dim]({i}/{n})[/dim]", style="cyan")
            )
        # Fresh KENT per subject; only the shared models are reused.
        attacker = None
        try:
            attacker = _make_attacker(avatar_dir, subject_id)
            attacker.run()
        except Exception as exc:
            # Single mode re-raises; batch mode logs and skips the failed subject.
            if not batch:
                raise
            console.print(f"[red]subject {subject_id} FAILED — skipped: {exc}[/red]")
            traceback.print_exc()
            failed.append(subject_id)
        finally:
            if batch:
                # Free per-subject VRAM; shared models are kept.
                del attacker
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if failed:
        console.print(
            f"[yellow]batch: {len(failed)}/{n} subject(s) failed: "
            f"{', '.join(str(s) for s in failed)}[/yellow]"
        )
    console.print(Panel("[bold green]Done[/bold green]", expand=False))


if __name__ == "__main__":
    def _normalize_config_schema(yaml_data: dict) -> dict:
        """Map legacy embedder/surrogate keys to `embedders`."""
        normalized = dict(yaml_data)

        if "embedders" not in normalized:
            legacy_embedder = normalized.get("embedder")
            legacy_variant = normalized.get("embedder_variant")
            if legacy_embedder is not None:
                primary = str(legacy_embedder)
                if legacy_variant:
                    primary = f"{primary}:{legacy_variant}"

                model_keys = [primary]
                fr_cfg = normalized.get("fr_ensemble")
                if isinstance(fr_cfg, dict):
                    for key in fr_cfg.get("surrogate_keys", []) or []:
                        key_str = str(key)
                        if key_str not in model_keys:
                            model_keys.append(key_str)

                normalized["embedders"] = model_keys

        normalized.pop("embedder", None)
        normalized.pop("embedder_variant", None)

        fr_cfg = normalized.get("fr_ensemble")
        if isinstance(fr_cfg, dict):
            fr_cfg = dict(fr_cfg)
            fr_cfg.pop("surrogate_keys", None)
            normalized["fr_ensemble"] = fr_cfg

        return normalized

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre.parse_known_args()

    if pre_args.config is not None:
        with open(pre_args.config) as f:
            yaml_data = _normalize_config_schema(yaml.safe_load(f) or {})
        cli_args = _yaml_to_cli_args(yaml_data) + remaining
    else:
        cli_args = remaining

    main(tyro.cli(MaskAccessoryConfig, args=cli_args))
