"""KENT: FR-driven adversarial masking of accessory Gaussians with optional CLIP style transfer."""

import math
import random
import shutil
import sys
from collections.abc import Sequence
from copy import copy as shallow_copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, NoReturn, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

console = Console()
from PIL import Image
from tqdm import tqdm

from ..config import (
    AVATARS_GT_DIR,
    DATASETS_DIR,
    GAUSSIAN_AVATARS_DIR,
    NERSEMBLE_GT_DIR,
    TEST_FAST_GT_DIR,
)
from ..models import FaceEmbedder, FaceNotDetectedError
from ..models.base import (
    FaceDetection,
    detect_face_for_embed,
    get_shared_insightface_detector,
)
from ..rendering.binding import (
    build_gaussian_knn_edges,
    build_gaussian_knn_laplacian,
    smooth_grad_over_graph,
)
from ..rendering.camera import (
    PipelineConfig,
    render_single_frame,
    render_without_accessory,
)
from ..rendering.model import (
    get_targeted_features,
    load_gaussians_with_accessory,
    set_targeted_features,
)
from ..utils import load_image_from_file, seed_experiment
from .fr_ensemble import (
    FREnsembleConfig,
    FREnsembleDiagnostics,
    FREnsembleState,
    build_surrogate_runtimes,
    compute_ensemble_gradient,
    precompute_reference_embeddings,
)
from .io import (
    append_jsonl,
    ensure_clip_output_structure,
    normalize_camera_angles,
    sha256_file,
    write_json,
    write_ply_with_clip_modifications,
)
from .losses import CLIPStyleLoss, graph_tv_loss

sys.path.append(GAUSSIAN_AVATARS_DIR.as_posix())

from utils.viewer_utils import OrbitCamera

_GT_ROOTS = (AVATARS_GT_DIR, NERSEMBLE_GT_DIR, TEST_FAST_GT_DIR)

# Minimum fraction of a crop window that must overlap the accessory footprint (any overlap is the fallback).
_PATCH_CROP_COVERAGE_FLOOR = 0.05

# Padding (fraction of bbox size) around the avatar's non-white bbox used to crop VGG/CLIP-dir inputs.
_CONTENT_BBOX_MARGIN = 0.15

def _crop_chw(chw: torch.Tensor, bbox: "tuple[int, int, int, int] | None") -> torch.Tensor:
    """Crop a (C, H, W) tensor to bbox=(top, left, h, w); returns as-is if bbox is None."""
    if bbox is None:
        return chw
    top, left, h, w = bbox
    return chw[:, top : top + h, left : left + w]

def _gt_roots(gt_dir: "str | Path | None" = None) -> tuple[Path, ...]:
    """GT gallery roots to search; an explicit `gt_dir` is searched alone."""
    if gt_dir is not None:
        return (Path(gt_dir),)
    return _GT_ROOTS

def _resolve_gt_frontal_image(subject: str, gt_dir: "str | Path | None" = None) -> Path:
    """Frontal GT photo of `subject` (filename ending in '_08'), else the first image alphabetically.

    `gt_dir` overrides the search roots; each root holds per-subject subdirectories.
    """
    roots = _gt_roots(gt_dir)
    for root in roots:
        d = root / subject
        if d.is_dir():
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if imgs:
                frontal = [p for p in imgs if p.stem.endswith("_08")]
                return frontal[0] if frontal else imgs[0]
    raise FileNotFoundError(f"no GT gallery for subject '{subject}' under {roots}")

def _resolve_subject_id(avatar_dir: "str | Path", gt_dir: "str | Path | None" = None) -> str:
    """Subject ID implied by `avatar_dir`.

    Supports <root>/<accessory>/avatars/<subject> and <root>/avatars/<subject>/<accessory>,
    picking whichever candidate has a GT gallery.
    """
    p = Path(avatar_dir)
    candidates = [p.name, p.parent.name]
    for root in _gt_roots(gt_dir):
        for cand in candidates:
            if (root / cand).is_dir():
                return cand
    return p.parent.name

def _print_fr_diagnostics(step: int, ensemble_loss: float, diag: FREnsembleDiagnostics) -> None:
    surrogate_keys = list(diag.per_surrogate_losses.keys())

    table = Table(show_header=True, header_style="bold blue", box=None, padding=(0, 1))
    table.add_column("metric", style="dim")
    for key in surrogate_keys:
        table.add_column(key, justify="right")

    table.add_row("weight", *[f"{diag.weights[k]:.3f}" for k in surrogate_keys])
    table.add_row("loss", *[f"{diag.per_surrogate_losses[k]:.4f}" for k in surrogate_keys])
    table.add_row("raw_norm", *[f"{diag.raw_norms[k]:.2e}" for k in surrogate_keys])

    console.print(Rule(f"[dim]step {step}  ensemble={ensemble_loss:.4f}[/dim]", style="dim"))
    console.print(table)

    if diag.raw_per_block_norms:
        block_labels = list(next(iter(diag.raw_per_block_norms.values())).keys())
        block_table = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 1))
        block_table.add_column("raw block norm (pre-joint-norm)", style="dim")
        for key in surrogate_keys:
            block_table.add_column(key, justify="right")
        for label in block_labels:
            block_table.add_row(
                label, *[f"{diag.raw_per_block_norms[k][label]:.2e}" for k in surrogate_keys]
            )
        console.print(block_table)

    if diag.pairwise_cosines:
        pairs = "  ".join(
            f"[dim]{k}[/dim]=[cyan]{v:.3f}[/cyan]" for k, v in diag.pairwise_cosines.items()
        )
        console.print(f"  cosines: {pairs}")

    if diag.low_norm_warnings:
        console.print(f"  [bold yellow]⚠ low norm:[/bold yellow] {', '.join(diag.low_norm_warnings)}")

@dataclass
class SharedMaskingModels:
    """Subject-independent models (FR ensemble, CLIP, VGG, detector) built once and shared across subjects.

    `rng_state_*` is the torch RNG state after construction; each subject restores it so the
    optimization's random stream matches a fresh single-subject process.
    """

    clip_loss: "CLIPStyleLoss | None"
    vgg: "object | None"  # VGGFeatureExtractor
    fr_runtimes: list
    shared_detector: object
    rng_state_cpu: torch.Tensor
    rng_state_cuda: "torch.Tensor | None"
    embedder_keys: tuple[str, ...]
    style_signature: tuple


class KENT:
    """CLIP-guided adversarial masking of accessory Gaussians against an FR ensemble."""

    def __init__(
        self,
        embedder_keys: tuple[str, ...],
        avatar_dir: str | Path,
        camera_boundary_angles: Optional[
            Tuple[float, float, float, float, float, float]
        ] = None,
        angle_aggregation: str = "mean",
        k_angles: int = 5,
        camera_sampling: str = "gaussian",
        camera_angle_std_scale: float = 0.5,
        coverage_fraction: float = 0.0,
        coverage_edge_beta: float = 0.0,
        anchor_sampling: str = "grid",
        anchor_mode: str = "exact",
        seed: int = 42,
        output_name: str = "KENTed",
        output_dir: "str | Path | None" = None,
        gt_dir: "str | Path | None" = None,
        subject_id: Optional[str] = None,
        optimize_target: "Sequence[str] | str" = ("dc", "ac"),
        random_init_accessory: bool = False,
        fr_smooth_steps: int = 0,
        fr_smooth_alpha: float = 0.5,
        fr_smooth_knn: int = 8,
        deform_smooth_steps: int = 0,
        deform_smooth_alpha: float = 0.5,
        scale_barrier_weight: float = 0.0,
        scale_barrier_band: float = 3.69,
        lambda_tv: float = 0.0,
        tv_knn: int = 8,
        iterations: int = 1000,
        lr_position: float = 0.0001,
        lr_position_final: float = 1e-6,
        lr_offset: float = 0.002,
        lr_color: float = 0.01,
        lr_ac: float | None = None,
        lr_scale: float = 0.005,
        lr_rotation: float = 0.001,
        lr_opacity: float = 0.05,
        epsilon_color: float | None = None,
        epsilon_scale: float | None = None,
        style_prompt: str | None = None,
        style_image: str | None = None,
        clip_anchor_image: str | Path | None = None,
        object_prompt: str = "accessory",
        lambda_fr: float = 1.0,
        lambda_clip_dir: float = 5.0,
        lambda_clip_patch: float = 90.0,
        lambda_style: float = 1.0,
        num_crops: int = 32,
        patch_checkpoint: bool = False,
        n_anchor_poses: int = 32,
        lambda_vgg: float = 0.8,
        fr_ensemble_config: FREnsembleConfig | None = None,
        target_identity_image: str | Path | None = None,
        synthetic_impersonation_target: str | None = None,
        target_identity_images: list[str | Path] | None = None,
        input_diversity: bool = False,
        show_preview: bool = False,
        preview_every: int = 10,
        checkpoint_every: int = 0,
        checkpoint_steps: tuple[int, ...] = (),
        monitor_every: int = 0,
        # Pull-scaling hyperparameters: each cross-objective gradient is scaled by its EMA-smoothed pull relative to a fixed init baseline.
        pull_calib_start: int = 5,
        pull_calib_end: int = 20,
        pull_ema_alpha: float = 0.9,
        # Pre-built shared models (load-once batch path); None builds them here.
        shared_models: "SharedMaskingModels | None" = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        seed_experiment(self.seed)
        self._shared_models = shared_models

        self.camera_angles = normalize_camera_angles(
            list(camera_boundary_angles) if camera_boundary_angles else None
        )
        self.angle_aggregation = angle_aggregation
        self.k_angles = k_angles
        self.camera_sampling = camera_sampling
        self.camera_angle_std_scale = camera_angle_std_scale
        self.coverage_fraction = coverage_fraction
        self.coverage_edge_beta = coverage_edge_beta
        self.anchor_sampling = anchor_sampling
        if anchor_sampling not in {"grid", "uniform", "gaussian"}:
            raise ValueError(
                f"anchor_sampling must be 'grid', 'uniform', or 'gaussian', "
                f"got '{anchor_sampling}'."
            )
        self.n_anchor_poses = n_anchor_poses
        # "exact": render each view's CLIP/VGG anchor on the fly at the sampled pose.
        # "lattice": draw views from the fixed `anchor_poses` lattice with precomputed anchors.
        if anchor_mode not in {"exact", "lattice"}:
            raise ValueError(f"anchor_mode must be 'exact' or 'lattice', got '{anchor_mode}'.")
        self.anchor_mode = anchor_mode
        self.pipeline, self.root_cam = self._init_orbit_cam()

        # Fixed pose set for per-view anchors.
        self.anchor_poses: list[tuple[float, float, float]] = self._build_anchor_poses()
        if 0 < self.n_anchor_poses != len(self.anchor_poses):
            console.print(
                f"[dim]anchor_sampling=[/dim][bold]{self.anchor_sampling}[/bold]: "
                f"requested n_anchor_poses={self.n_anchor_poses}, built "
                f"{len(self.anchor_poses)} (rounded for axis-aligned lattice)."
            )
        self.n_anchor_poses = len(self.anchor_poses)

        if len(embedder_keys) == 0:
            raise ValueError("embedder_keys must contain at least one model key.")
        self.embedder_keys = tuple(embedder_keys)

        self.avatar_dir = avatar_dir
        self.gaussians, self.accessory_mask = load_gaussians_with_accessory(
            point_path=Path(avatar_dir) / "point_cloud.ply",
        )

        n_total = len(self.accessory_mask)
        n_acc = self.accessory_mask.sum().item()
        console.print(f"Loaded avatar: [bold]{n_total}[/bold] gaussians  [dim]({n_total - n_acc} avatar / {n_acc} accessory)[/dim]")

        # Dodge reference: the subject's frontal GT photo.
        self.gt_dir = gt_dir
        subject = subject_id or _resolve_subject_id(avatar_dir, gt_dir)
        gt_image_path = _resolve_gt_frontal_image(subject, gt_dir)
        self.subject = subject
        self.target_image_path = gt_image_path.as_posix()
        _cam = "GT frontal" if gt_image_path.stem.endswith("_08") else "GT fallback — no '_08' camera"
        console.print(
            f"FR dodge reference: [bold]{gt_image_path}[/bold]  [dim](subject={subject}, {_cam})[/dim]"
        )

        # Optimization targets: any combination of the accessory DOF ("all" expands to every one
        # except "offset"). "offset" is a single translation vector shared by all accessory
        # Gaussians (3 DOF) and must be requested explicitly.
        _DOF = ["position", "dc", "ac", "scale", "rotation", "opacity"]
        _EXTRA_DOF = ["offset"]
        _alias = {"rot": "rotation", "pos": "position"}
        if isinstance(optimize_target, str):
            raw = optimize_target.lower().replace(" ", "").split("+")
        else:
            raw = [str(t).lower().strip() for t in optimize_target]
        targets: set[str] = set()
        for t in raw:
            t = _alias.get(t, t)
            if t == "all":
                targets.update(_DOF)
            elif t:
                targets.add(t)
        unknown = targets - set(_DOF) - set(_EXTRA_DOF)
        if unknown:
            raise ValueError(
                f"Invalid optimize_target entries {sorted(unknown)}. "
                f"Choose any of {_DOF + _EXTRA_DOF} (or 'all', which covers {_DOF})."
            )
        if not targets:
            raise ValueError(
                f"optimize_target must select at least one of {_DOF + _EXTRA_DOF} (or 'all')."
            )

        self.optimize_offset = "offset" in targets
        self.optimize_position = "position" in targets
        self.optimize_scale = "scale" in targets
        self.optimize_rotation = "rotation" in targets
        self.optimize_opacity = "opacity" in targets

        # dc / ac select the SH block (DC, AC or DCAC); the full DOF set is `self.optimize_target`.
        opt_dc = "dc" in targets
        opt_ac = "ac" in targets
        self.optimize_color = opt_dc or opt_ac
        self.sh_block = "DCAC" if (opt_dc and opt_ac) else "DC" if opt_dc else "AC" if opt_ac else "DCAC"

        # Canonical string for metadata and output subdir.
        self.optimize_target = "+".join(d for d in _DOF + _EXTRA_DOF if d in targets)

        self.iterations = iterations
        self.lr_position = lr_position
        self.lr_position_final = lr_position_final
        self.lr_offset = lr_offset
        self.lr_color = lr_color
        # AC learning rate; default lr_color/20 (3DGS feature_lr/20 for higher-order SH).
        self.lr_ac = lr_color / 20.0 if lr_ac is None else lr_ac
        self._ac_lr_factor = (self.lr_ac / lr_color) if lr_color > 0 else 1.0
        self.lr_scale = lr_scale
        self.lr_rotation = lr_rotation
        self.lr_opacity = lr_opacity
        self.epsilon_color = epsilon_color
        if epsilon_scale is not None and epsilon_scale < 1.0:
            raise ValueError(
                f"epsilon_scale is a LINEAR growth ratio vs init and must be >= 1.0 "
                f"(1.0 freezes growth entirely); got {epsilon_scale}."
            )
        self.epsilon_scale = epsilon_scale
        self.lambda_fr = lambda_fr
        self.lambda_clip_dir = lambda_clip_dir
        self.lambda_clip_patch = lambda_clip_patch
        self.lambda_style = lambda_style
        self.lambda_vgg = lambda_vgg
        self.monitor_every = monitor_every
        # Pull-scaling state: FR and style have their own factors; VGG/TV use a generic per-key factor.
        self.pull_calib_start = pull_calib_start
        self.pull_calib_end = pull_calib_end
        self.pull_ema_alpha = pull_ema_alpha
        self._fr_pull_baseline: float | None = None
        self._fr_pull_accum: list[float] = []
        self._fr_pull_factor: float = 1.0
        self._fr_pull_M: float | None = None
        self._fr_pull_ema: float | None = None
        self._fr_gfr_norm: float | None = None
        self._style_pull_baseline: float | None = None
        self._style_pull_accum: list[float] = []
        self._style_pull_factor: float = 1.0
        self._style_pull_ema: float | None = None
        self._style_pull_M: float | None = None
        self._pull_state: dict[str, dict] = {}
        # Monitoring scratch: last per-block style/VGG gradients and cached patch-crop-hit rate.
        self._last_style_block_grads: dict[str, list[torch.Tensor]] = {}
        self._acc_crop_hit_rate: float | None = None
        self.checkpoint_every = checkpoint_every
        normalized_checkpoint_steps = sorted({int(step) for step in checkpoint_steps if int(step) > 0})
        self.checkpoint_steps = tuple(
            step for step in normalized_checkpoint_steps if step <= self.iterations
        )
        skipped_steps = [step for step in normalized_checkpoint_steps if step > self.iterations]
        if skipped_steps:
            console.print(
                "[yellow]Warning:[/yellow] ignoring checkpoint steps beyond the run length: "
                + ", ".join(str(step) for step in skipped_steps)
            )

        self.random_init_accessory = random_init_accessory
        if shared_models is not None and random_init_accessory:
            # random_init draws per-subject torch RNG before model construction, which the single
            # captured RNG state of the load-once path cannot reproduce.
            raise ValueError(
                "shared_models (load-once batch path) does not support random_init_accessory=True; "
                "run those subjects one at a time (single --subject-id)."
            )

        self.style_prompt = style_prompt
        self.style_image = style_image
        self.object_prompt = object_prompt

        # Init copies of geometry params (reference for deformation projection and scale caps).
        self.acc_xyz_init: torch.Tensor | None = None
        self.acc_scaling_init: torch.Tensor | None = None
        self.acc_rotation_init: torch.Tensor | None = None
        self.acc_opacity_init: torch.Tensor | None = None

        # Whole-asset translation: one local-frame vector added to every accessory Gaussian.
        self.acc_offset: torch.nn.Parameter | None = None
        if self.optimize_offset:
            # A constant local offset is a rigid world translation only if all accessory Gaussians
            # share one binding face (aligner's `closest` mode); otherwise it would shear the asset.
            if getattr(self.gaussians, "binding", None) is not None:
                _faces = torch.unique(self.gaussians.binding[self.accessory_mask])
                if _faces.numel() > 1:
                    raise ValueError(
                        f"optimize_target includes 'offset', but this accessory is bound to "
                        f"{_faces.numel()} distinct FLAME faces. A shared local offset is only a "
                        f"rigid translation for a single-face binding; here it would shear the "
                        f"accessory. Re-bind with the 'closest' anchor, or drop 'offset'."
                    )
            self.acc_offset = torch.nn.Parameter(
                torch.zeros(3, device=self.gaussians._xyz.device, dtype=self.gaussians._xyz.dtype)
            )

        self.acc_xyz: torch.nn.Parameter | None = None
        if self.optimize_position:
            acc_xyz = self.gaussians._xyz[self.accessory_mask].clone().detach()
            self.acc_xyz = torch.nn.Parameter(acc_xyz)
            self.acc_xyz_init = acc_xyz.clone()

        self.acc_features: torch.nn.Parameter | None = None
        self.acc_features_init: torch.Tensor | None = None
        if self.optimize_color:
            acc_feats = (
                get_targeted_features(self.gaussians, self.sh_block)[
                    self.accessory_mask
                ]
                .clone()
                .detach()
            )
            if self.random_init_accessory:
                # Randomize only the base color (DC) to per-Gaussian uniform sRGB and zero AC.
                _C0 = 0.28209479177387814  # SH degree-0 basis (sh_utils.RGB2SH)
                rand_dc = (torch.rand_like(acc_feats[:, :1, :]) - 0.5) / _C0
                acc_feats = torch.zeros_like(acc_feats)
                acc_feats[:, :1, :] = rand_dc
            self.acc_features = torch.nn.Parameter(acc_feats)
            if self.epsilon_color is not None:
                self.acc_features_init = acc_feats.clone()

        self.acc_scaling: torch.nn.Parameter | None = None
        self.acc_rotation: torch.nn.Parameter | None = None
        self.acc_opacity: torch.nn.Parameter | None = None
        if self.optimize_scale:
            self.acc_scaling = torch.nn.Parameter(
                self.gaussians._scaling[self.accessory_mask].clone().detach()
            )
            self.acc_scaling_init = self.acc_scaling.data.clone()
        if self.optimize_rotation:
            self.acc_rotation = torch.nn.Parameter(
                self.gaussians._rotation[self.accessory_mask].clone().detach()
            )
            self.acc_rotation_init = self.acc_rotation.data.clone()
        if self.optimize_opacity:
            self.acc_opacity = torch.nn.Parameter(
                self.gaussians._opacity[self.accessory_mask].clone().detach()
            )
            self.acc_opacity_init = self.acc_opacity.data.clone()

        # Snapshot of the accessory parameters at init, used to render appearance anchors at any pose.
        self._anchor_init: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in (
                ("features", self.acc_features),
                ("xyz", self.acc_xyz),
                ("scaling", self.acc_scaling),
                ("rotation", self.acc_rotation),
                ("opacity", self.acc_opacity),
            )
            if param is not None
        }

        # Accessory graph Laplacian for smoothing the FR gradient; rows follow accessory_mask order.
        self.fr_smooth_steps = fr_smooth_steps
        self.fr_smooth_alpha = fr_smooth_alpha
        self.deform_smooth_steps = deform_smooth_steps
        self.deform_smooth_alpha = deform_smooth_alpha
        self.scale_barrier_weight = scale_barrier_weight
        self.scale_barrier_band = scale_barrier_band
        self._fr_graph_L: torch.Tensor | None = None
        if self.fr_smooth_steps > 0 or self.deform_smooth_steps > 0:
            acc_xyz_init = self.gaussians._xyz[self.accessory_mask].detach()
            self._fr_graph_L = build_gaussian_knn_laplacian(acc_xyz_init, k=fr_smooth_knn)
            console.print(
                f"[green]✓[/green] accessory kNN(k={fr_smooth_knn}) graph over "
                f"{acc_xyz_init.shape[0]} Gaussians "
                f"(fr_smooth_steps={fr_smooth_steps}, deform_smooth_steps={deform_smooth_steps}, α={fr_smooth_alpha})"
            )

        # Graph total-variation regularizer over an undirected kNN edge list of accessory Gaussian centers.
        self.lambda_tv = lambda_tv
        self.tv_knn = tv_knn
        self._tv_edges: torch.Tensor | None = None
        if self.lambda_tv > 0:
            acc_xyz_tv = self.gaussians._xyz[self.accessory_mask].detach()
            self._tv_edges = build_gaussian_knn_edges(acc_xyz_tv, k=tv_knn)
            _tv_attrs = [
                name
                for name, on in (
                    ("color", self.optimize_color),
                    ("position", self.optimize_position),
                    ("scale", self.optimize_scale),
                    ("rotation", self.optimize_rotation),
                    ("opacity", self.optimize_opacity),
                )
                if on
            ]
            console.print(
                f"[green]✓[/green] accessory TV kNN(k={tv_knn}) graph: "
                f"{self._tv_edges.shape[1]} edges over {acc_xyz_tv.shape[0]} Gaussians "
                f"(λ_tv={lambda_tv}, attrs={'+'.join(_tv_attrs) or 'none'})"
            )

        # CLIP style loss (optional); per-view anchors come from renders.
        self.clip_loss: CLIPStyleLoss | None = None
        self.source_clip_features: torch.Tensor | None = None
        self.clip_anchor_image_path: str | None = None
        self.clip_anchor_features: dict[tuple[float, float, float], torch.Tensor] = {}
        # Full-frame anchor for the patch term; the directional term uses content-cropped anchors.
        self.clip_anchor_features_full: dict[tuple[float, float, float], torch.Tensor] = {}
        # Per-pose crop origins overlapping the accessory footprint (constrained patch cropping).
        self.clip_crop_positions: dict[tuple[float, float, float], "torch.Tensor | None"] = {}
        # Per-pose avatar (non-white) bbox for cropping VGG + CLIP-dir inputs off the background.
        self.content_bbox: dict[tuple[float, float, float], "tuple[int, int, int, int] | None"] = {}
        self.vgg_anchor_features: dict[tuple[float, float, float], dict[str, torch.Tensor]] = {}
        self.vgg: "VGGFeatureExtractor | None" = None
        has_style = style_prompt is not None or style_image is not None
        if has_style:
            if shared_models is not None:
                if shared_models.clip_loss is None:
                    raise ValueError(
                        "style is enabled but shared_models was built without a CLIP style loss; "
                        "rebuild shared_models with the same style_prompt/style_image."
                    )
                self.clip_loss = shared_models.clip_loss
            else:
                self.clip_loss = CLIPStyleLoss(
                    style_prompt=style_prompt,
                    style_image_path=style_image,
                    object_prompt=object_prompt,
                    num_crops=num_crops,
                    use_checkpoint=patch_checkpoint,
                    device=self.device,
                )
            if clip_anchor_image is not None:
                self.clip_anchor_image_path = (
                    clip_anchor_image
                    if isinstance(clip_anchor_image, str)
                    else clip_anchor_image.as_posix()
                )
                anchor_chw = load_image_from_file(self.clip_anchor_image_path).to(self.device)
                self.source_clip_features = self.clip_loss.compute_source_features(anchor_chw)
                console.print(
                    f"CLIP anchor: [bold]{Path(self.clip_anchor_image_path).name}[/bold]  "
                    f"[dim](source features cached at init)[/dim]"
                )
            elif self.n_anchor_poses <= 0:
                console.print(
                    "[yellow]Warning:[/yellow] no anchor poses and no clip_anchor_image; "
                    "CLIP loss will be skipped."
                )
        elif clip_anchor_image is not None:
            console.print(
                "[yellow]Warning:[/yellow] clip_anchor_image is ignored when no style is set."
            )

        # Per-view anchors: the init render (avatar + accessory at init parameters) is the
        # baseline for both the CLIP directional loss and the VGG content loss.
        if self.clip_loss is not None:
            if shared_models is not None:
                if shared_models.vgg is None:
                    raise ValueError(
                        "style is enabled but shared_models was built without VGG; rebuild it."
                    )
                self.vgg = shared_models.vgg
            else:
                from .vgg import VGGFeatureExtractor

                self.vgg = VGGFeatureExtractor(self.device)
            if self.anchor_mode == "lattice" and self.anchor_poses:
                # Lattice mode: precompute anchors at every lattice pose; VGG maps are kept on the host.
                for pose in self.anchor_poses:
                    a = self._anchor_for(pose)
                    self.clip_crop_positions[pose] = a["crop"]
                    self.content_bbox[pose] = a["bbox"]
                    self.clip_anchor_features[pose] = a["clip"]
                    self.clip_anchor_features_full[pose] = a["clip_full"]
                    self.vgg_anchor_features[pose] = {k: v.cpu() for k, v in a["vgg"].items()}
                console.print(
                    f"Cached per-view anchors at [bold]{len(self.anchor_poses)}[/bold] poses "
                    f"[dim](anchor_mode=lattice; CLIP on GPU + VGG on CPU)[/dim]"
                )
            else:
                console.print(
                    "Appearance anchors: [bold]exact, per drawn pose[/bold] "
                    "[dim](anchor_mode=exact; rendered on the fly at init parameters)[/dim]"
                )

        # FR model suite (single model or ensemble).
        base_fr_cfg = fr_ensemble_config if fr_ensemble_config is not None else FREnsembleConfig()
        self.fr_ensemble_config = replace(base_fr_cfg, surrogate_keys=self.embedder_keys)
        # Fresh per-subject EMA weighting state.
        self.fr_ensemble_state = FREnsembleState()
        if shared_models is not None:
            if tuple(shared_models.embedder_keys) != tuple(self.embedder_keys):
                raise ValueError(
                    f"shared_models was built for surrogates {shared_models.embedder_keys} "
                    f"but this subject uses {self.embedder_keys}; rebuild per fold."
                )
            self.fr_runtimes = shared_models.fr_runtimes
        else:
            self.fr_runtimes = build_surrogate_runtimes(self.fr_ensemble_config, self.device)
        self.fr_runtime_by_key = {
            runtime.model_key: runtime for runtime in self.fr_runtimes
        }
        # Shared face detector: detection runs once per rendered view instead of once per surrogate.
        self._detector_ctx_id = 0 if self.device.type == "cuda" else -1
        self._shared_detector = (
            shared_models.shared_detector
            if shared_models is not None
            else get_shared_insightface_detector(self._detector_ctx_id)
        )
        self.fr_reference_embeddings = precompute_reference_embeddings(
            self.fr_runtimes,
            load_image_from_file(self.target_image_path)
            .permute(1, 2, 0)
            .to(self.device),
        )

        # Impersonation mode: optimize toward a target identity instead of away from the source.
        # Variants: target_identity_image, synthetic "anti_source" (negated source embedding),
        # synthetic "centroid" (mean of multiple target images).
        _has_real_target = target_identity_image is not None
        _has_synthetic = synthetic_impersonation_target is not None
        if _has_real_target and _has_synthetic:
            raise ValueError("Provide either target_identity_image or synthetic_impersonation_target, not both.")
        self.impersonation_mode = _has_real_target or _has_synthetic
        # The impersonation loss is >= 0, so the raw-cosine weight floor is not used.
        if self.impersonation_mode:
            self.fr_ensemble_config = replace(self.fr_ensemble_config, weight_floor=0.0)
        self.synthetic_impersonation_target = synthetic_impersonation_target
        self.target_identity_image_path: str | None = None
        self.target_identity_image_paths: list[str] = []
        self.fr_target_embeddings: dict[str, torch.Tensor] = {}
        if _has_real_target:
            self.target_identity_image_path = (
                target_identity_image
                if isinstance(target_identity_image, str)
                else target_identity_image.as_posix()  # type: ignore[union-attr]
            )
            self.fr_target_embeddings = precompute_reference_embeddings(
                self.fr_runtimes,
                load_image_from_file(self.target_identity_image_path)
                .permute(1, 2, 0)
                .to(self.device),
            )
            console.print(
                f"Impersonation mode: target=[bold]{Path(self.target_identity_image_path).name}[/bold]"
            )
        elif _has_synthetic:
            if synthetic_impersonation_target == "anti_source":
                # t_m = normalize(-e_m(source)): maximally repulsive from source in each embedding space
                self.fr_target_embeddings = {
                    k: F.normalize(-v, dim=-1)
                    for k, v in self.fr_reference_embeddings.items()
                }
                console.print("Impersonation mode: [bold]anti_source[/bold]  [dim](synthetic — negated source embedding)[/dim]")
            elif synthetic_impersonation_target == "centroid":
                if not target_identity_images:
                    raise ValueError("synthetic_impersonation_target='centroid' requires target_identity_images.")
                self.target_identity_image_paths = [
                    p if isinstance(p, str) else p.as_posix()
                    for p in target_identity_images
                ]
                # Embed each image per surrogate, mean-pool, normalize → centroid
                with torch.no_grad():
                    stacked: dict[str, list[torch.Tensor]] = {rt.model_key: [] for rt in self.fr_runtimes}
                    for img_path in self.target_identity_image_paths:
                        img = load_image_from_file(img_path).permute(1, 2, 0).to(self.device)
                        for runtime in self.fr_runtimes:
                            model = cast(Callable[[torch.Tensor], torch.Tensor], runtime.model)
                            emb = model(img)
                            stacked[runtime.model_key].append(emb.detach())
                    self.fr_target_embeddings = {
                        k: F.normalize(torch.stack(v).mean(dim=0), dim=-1)
                        for k, v in stacked.items()
                    }
                n_imgs = len(self.target_identity_image_paths)
                console.print(f"Impersonation mode: [bold]centroid[/bold]  [dim](synthetic — mean of {n_imgs} identities)[/dim]")
            else:
                raise ValueError(
                    f"Unknown synthetic_impersonation_target: '{synthetic_impersonation_target}'. "
                    "Use 'anti_source' or 'centroid'."
                )

        self.input_diversity = input_diversity
        if input_diversity:
            console.print("Input diversity: [bold]on[/bold]  [dim](resize+pad, blur, brightness)[/dim]")

        # Style subdir: use prompt/image name when available, else optimize_target
        if style_prompt is not None:
            self.style_subdir = style_prompt.replace(" ", "_")
        elif style_image is not None:
            self.style_subdir = Path(style_image).stem
        else:
            self.style_subdir = self.optimize_target.replace("+", "_")

        self.embedder_tag = "__".join(key.replace(":", "_") for key in self.embedder_keys)
        self.output_base_name = f"{output_name}_{self.embedder_tag}"
        self.output_dir_override = Path(output_dir) if output_dir is not None else None

        self.show_preview = show_preview
        self.preview_every = preview_every
        self._preview_fig = None

        # Load-once path: restore the torch RNG state captured after model construction so the
        # crop-sampling stream matches a fresh single-subject process (python/numpy RNG are unchanged).
        if shared_models is not None:
            torch.set_rng_state(shared_models.rng_state_cpu)
            if shared_models.rng_state_cuda is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(shared_models.rng_state_cuda)

    @classmethod
    def build_shared_models(
        cls,
        *,
        embedder_keys: tuple[str, ...],
        fr_ensemble_config: FREnsembleConfig,
        seed: int,
        device: "torch.device | None" = None,
        style_prompt: str | None = None,
        style_image: str | None = None,
        object_prompt: str = "accessory",
        num_crops: int = 32,
        patch_checkpoint: bool = True,
    ) -> "SharedMaskingModels":
        """Build the subject-independent models once for reuse across subjects.

        Construction order (CLIP, VGG, FR) and the leading seed_experiment(seed) must mirror
        __init__ so the captured torch RNG state matches the single-subject path.
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        has_style = style_prompt is not None or style_image is not None

        seed_experiment(seed)  # same reset the single-subject __init__ performs at its top
        clip_loss: "CLIPStyleLoss | None" = None
        vgg = None
        if has_style:
            clip_loss = CLIPStyleLoss(
                style_prompt=style_prompt,
                style_image_path=style_image,
                object_prompt=object_prompt,
                num_crops=num_crops,
                use_checkpoint=patch_checkpoint,
                device=device,
            )
            from .vgg import VGGFeatureExtractor

            vgg = VGGFeatureExtractor(device)

        fr_cfg = replace(fr_ensemble_config, surrogate_keys=tuple(embedder_keys))
        fr_runtimes = build_surrogate_runtimes(fr_cfg, device)
        detector = get_shared_insightface_detector(0 if device.type == "cuda" else -1)

        rng_state_cpu = torch.get_rng_state()
        rng_state_cuda = (
            torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        )
        return SharedMaskingModels(
            clip_loss=clip_loss,
            vgg=vgg,
            fr_runtimes=fr_runtimes,
            shared_detector=detector,
            rng_state_cpu=rng_state_cpu,
            rng_state_cuda=rng_state_cuda,
            embedder_keys=tuple(embedder_keys),
            style_signature=(
                style_prompt,
                str(style_image) if style_image else None,
                object_prompt,
                num_crops,
                patch_checkpoint,
            ),
        )

    def _avatar_output_id(self) -> str:
        avatar_dir = Path(self.avatar_dir)
        # <accessory>/avatars/<subject> layout: the subject is the unique id; the legacy layout
        # uses "<subject>_<accessory>".
        if avatar_dir.name == self.subject:
            return self.subject
        return f"{avatar_dir.parent.name}_{avatar_dir.name}"

    def _run_output_dir(self) -> Path:
        if self.output_dir_override is not None:
            return self.output_dir_override
        return DATASETS_DIR / f"seed{self.seed}" / self.output_base_name / self.style_subdir

    def _write_snapshot(self, output_dir: Path, avatar_id: str) -> None:
        ensure_clip_output_structure(output_dir, avatar_id)

        with torch.no_grad():
            rgb = self.render_with_modifications()
        rgb_np = (np.clip(rgb.cpu().detach().numpy(), 0, 1) * 255).astype(np.uint8)
        render_path = output_dir / "renders" / f"{avatar_id}.png"
        Image.fromarray(rgb_np).save(render_path)

        orig_ply_path = Path(self.avatar_dir) / "point_cloud.ply"
        orig_flame_path = Path(self.avatar_dir) / "flame_param.npz"
        ply_output_path = output_dir / "avatars" / avatar_id / "point_cloud.ply"

        acc_mask_cpu = self.accessory_mask.cpu()

        # Bake the whole-asset offset into the written positions (taken from the model when
        # position is not optimized).
        _out_positions = self.acc_xyz.detach() if (self.optimize_position and self.acc_xyz is not None) else None
        if self.optimize_offset and self.acc_offset is not None:
            _base = _out_positions if _out_positions is not None else self.gaussians._xyz[self.accessory_mask].detach()
            _out_positions = _base + self.acc_offset.detach()

        write_ply_with_clip_modifications(
            original_ply_path=orig_ply_path,
            output_ply_path=ply_output_path,
            accessory_mask=acc_mask_cpu,
            features_type=self.sh_block,
            new_features=self.acc_features.detach() if self.optimize_color and self.acc_features is not None else None,
            new_positions=_out_positions,  # offset already baked in above
            new_opacity=self.acc_opacity.detach() if self.optimize_opacity and self.acc_opacity is not None else None,
            new_scaling=self.acc_scaling.detach() if self.optimize_scale and self.acc_scaling is not None else None,
            new_rotation=self.acc_rotation.detach() if self.optimize_rotation and self.acc_rotation is not None else None,
        )

        if orig_flame_path.exists():
            shutil.copyfile(orig_flame_path, ply_output_path.parent / "flame_param.npz")

        # run_metadata.json is written at run start; merge learned values (offset) here.
        if self.optimize_offset and self.acc_offset is not None:
            meta_path = ply_output_path.parent / "run_metadata.json"
            if meta_path.exists():
                import json

                meta = json.loads(meta_path.read_text())
                meta["final_offset"] = [float(v) for v in self.acc_offset.detach().cpu()]
                write_json(meta_path, meta)

    def _should_save_checkpoint(self, current_step: int) -> bool:
        if self.checkpoint_every > 0 and current_step % self.checkpoint_every == 0:
            return True
        return current_step in self.checkpoint_steps

    def _save_checkpoint(
        self,
        run_output_dir: Path,
        avatar_id: str,
        current_step: int,
        step_sims: dict[str, float],
        agg_sim: float,
    ) -> None:
        checkpoint_dir = run_output_dir / "checkpoints" / f"step_{current_step:04d}"
        self._write_snapshot(checkpoint_dir, avatar_id)
        write_json(
            checkpoint_dir / "snapshot_metadata.json",
            {
                "step": current_step,
                "ensemble_similarity": agg_sim,
                "per_surrogate_similarity": step_sims,
            },
        )
        try:
            _ckpt_label = checkpoint_dir.relative_to(DATASETS_DIR)
        except ValueError:  # output_dir override may live outside datasets/
            _ckpt_label = checkpoint_dir
        console.print(f"[green]✓[/green] Checkpoint saved: [bold]{_ckpt_label}[/bold]")

    def _threshold_for(self, model_key: str) -> float | None:
        rt = self.fr_runtime_by_key.get(model_key)
        if rt is not None:
            return getattr(rt.spec, "threshold", None)
        return None

    def _init_preview(self, keys: list[str]) -> None:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, (ax_img, ax_sim) = plt.subplots(
            1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1]}
        )
        fig.suptitle("KENT Live Preview", fontweight="bold", fontsize=12)
        fig.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.12, wspace=0.35)

        ax_sim.barh(keys, [0.0] * len(keys))
        ax_sim.set_xlim(-1, 1)
        ax_sim.axvline(x=0, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        ax_sim.set_xlabel("Cosine similarity", fontsize=9)
        ax_sim.set_title("Per-surrogate similarity", fontsize=10)
        ax_sim.tick_params(axis="y", labelsize=8)

        ax_img.axis("off")

        self._preview_fig = (fig, ax_img, ax_sim, plt)

    @staticmethod
    def _crop_face(rgb_np: np.ndarray) -> np.ndarray:
        H, W = rgb_np.shape[:2]
        x1, x2 = W * 3 // 10, W * 7 // 10   # center 40 % width
        y1, y2 = H // 10, H * 8 // 10        # 10–80 % height
        return rgb_np[y1:y2, x1:x2]

    def _update_preview(
        self,
        step: int,
        rgb_hwc: torch.Tensor,
        sims: dict[str, float],
    ) -> None:
        keys = list(sims.keys())
        if self._preview_fig is None:
            self._init_preview(keys)
        fig, ax_img, ax_sim, plt = self._preview_fig  # type: ignore[misc]

        rgb_np = (torch.clamp(rgb_hwc, 0, 1).cpu().detach().numpy() * 255).astype(np.uint8)
        ax_img.clear()
        ax_img.imshow(self._crop_face(rgb_np), aspect="auto")
        ax_img.set_title(f"Step {step} / {self.iterations}", fontsize=10)
        ax_img.axis("off")

        ax_sim.clear()
        vals = [sims[k] for k in keys]
        thresholds = [self._threshold_for(k) for k in keys]

        # Green = above threshold (still verifying); red = below (dodged).
        # Gray = threshold unknown.
        colors = []
        for v, th in zip(vals, thresholds):
            if th is None:
                colors.append("#7f8c8d")
            elif v > th:
                colors.append("#2ecc71")
            else:
                colors.append("#e74c3c")

        ax_sim.barh(keys, vals, color=colors)
        ax_sim.set_xlim(-1, 1)
        ax_sim.axvline(x=0, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        ax_sim.set_xlabel("Cosine similarity", fontsize=9)
        ax_sim.set_title("Per-surrogate similarity", fontsize=10)
        ax_sim.tick_params(axis="y", labelsize=8)

        # Per-bar threshold markers.
        for i, th in enumerate(thresholds):
            if th is not None:
                ax_sim.plot(
                    [th, th], [i - 0.4, i + 0.4],
                    color="black", linewidth=2, zorder=5,
                )

        # Value labels placed just past the bar end, clamped inside the axes.
        for i, v in enumerate(vals):
            label_x = min(v + 0.05, 0.88) if v >= 0 else max(v - 0.05, -0.88)
            ax_sim.text(label_x, i, f"{v:.3f}", va="center", fontsize=9)

        # No tight_layout; margins are fixed in _init_preview.
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.001)

    def _compute_similarity_map(self, rgb_hwc: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute per-model FR similarity for a rendered image."""
        similarities: dict[str, torch.Tensor] = {}
        for runtime in self.fr_runtimes:
            model = cast(Callable[[torch.Tensor], torch.Tensor], runtime.model)
            emb = model(rgb_hwc)
            ref_emb = self.fr_reference_embeddings[runtime.model_key]
            similarities[runtime.model_key] = torch.cosine_similarity(
                emb,
                ref_emb.expand_as(emb),
                dim=1,
            ).mean()
        return similarities

    def _init_orbit_cam(
        self,
        height: int = 540,
        width: int = 960,
        radius: int = 1,
        fovy: int = 20,
        bg_color: list[float] | None = None,
    ) -> tuple[PipelineConfig, OrbitCamera]:
        """Initialize orbit camera for rendering."""
        if bg_color is None:
            bg_color = [1.0, 1.0, 1.0]
        pipeline = PipelineConfig(background_color=bg_color)
        root_cam = OrbitCamera(width, height, r=radius, fovy=fovy, convention="opencv")
        return pipeline, root_cam

    def _build_anchor_poses(self) -> list[tuple[float, float, float]]:
        """Build the fixed anchor pose set per self.anchor_sampling ('grid', 'uniform' or 'gaussian')."""
        if self.n_anchor_poses <= 0:
            return []

        poses: list[tuple[float, float, float]] = []
        for (
            x_min, x_max,
            y_min, y_max,
            z_min, z_max,
        ) in self.camera_angles:
            if self.anchor_sampling == "grid":
                poses.extend(
                    self._grid_for_range(
                        x_min, x_max, y_min, y_max, z_min, z_max,
                        n_target=self.n_anchor_poses,
                    )
                )
            else:
                for _ in range(self.n_anchor_poses):
                    poses.append(
                        (
                            self._sample_angle(x_min, x_max, sampling=self.anchor_sampling),
                            self._sample_angle(y_min, y_max, sampling=self.anchor_sampling),
                            self._sample_angle(z_min, z_max, sampling=self.anchor_sampling),
                        )
                    )
        return poses

    @staticmethod
    def _grid_for_range(
        x_min: float, x_max: float,
        y_min: float, y_max: float,
        z_min: float, z_max: float,
        n_target: int,
    ) -> list[tuple[float, float, float]]:
        """Cell-centered lattice over the axis-aligned angle box with ~n_target poses.

        Per-axis counts give equal density per unit angular extent across non-degenerate axes.
        """
        import numpy as np

        extents = [x_max - x_min, y_max - y_min, z_max - z_min]
        mins = [x_min, y_min, z_min]
        active = [i for i, e in enumerate(extents) if e > 0]

        if not active:
            return [(x_min, y_min, z_min)]

        active_extents = [extents[i] for i in active]
        geo_mean = float(np.prod(active_extents)) ** (1.0 / len(active))
        base = n_target ** (1.0 / len(active))
        counts = {
            i: max(1, int(round(base * (extents[i] / geo_mean))))
            for i in active
        }

        grids: list[list[float]] = []
        for axis in range(3):
            if axis in counts:
                k = counts[axis]
                step = extents[axis] / k
                grids.append([mins[axis] + step * (j + 0.5) for j in range(k)])
            else:
                grids.append([float(mins[axis])])

        poses: list[tuple[float, float, float]] = []
        for x in grids[0]:
            for y in grids[1]:
                for z in grids[2]:
                    poses.append((float(x), float(y), float(z)))
        return poses

    def _sample_angle(
        self,
        low: float,
        high: float,
        sampling: str | None = None,
    ) -> float:
        """Sample a camera angle using `camera_sampling`, or `sampling` if given."""
        strategy = sampling if sampling is not None else self.camera_sampling
        if strategy == "edge" and low != high and self.coverage_edge_beta > 0:
            # U-shaped Beta(b, b), b < 1: concentrates samples near the range extremes.
            t = random.betavariate(self.coverage_edge_beta, self.coverage_edge_beta)
            return low + t * (high - low)
        if strategy == "uniform" or low == high:
            return random.uniform(low, high)
        mean = (low + high) / 2.0
        std = (high - low) * self.camera_angle_std_scale
        return max(low, min(high, random.gauss(mean, std)))

    def _apply_orbit(self, orbit_cam: tuple[float, float, float]) -> None:
        orbit_x, orbit_y, orbit_z = orbit_cam
        if orbit_x != 0:
            self.root_cam.orbit_x(orbit_x)
        if orbit_y != 0:
            self.root_cam.orbit_y(orbit_y)
        if orbit_z != 0:
            self.root_cam.orbit_z(orbit_z)

    def _unapply_orbit(self, orbit_cam: tuple[float, float, float]) -> None:
        orbit_x, orbit_y, orbit_z = orbit_cam
        if orbit_z != 0:
            self.root_cam.orbit_z(-orbit_z)
        if orbit_y != 0:
            self.root_cam.orbit_y(-orbit_y)
        if orbit_x != 0:
            self.root_cam.orbit_x(-orbit_x)

    def _sample_anchor_poses(self) -> list[tuple[float, float, float]]:
        """Pick k_angles poses uniformly from the pre-computed anchor pose set."""
        if not self.anchor_poses:
            return self._sample_camera_angles()
        # With replacement (uniform over the lattice).
        return random.choices(self.anchor_poses, k=self.k_angles)

    def _sample_camera_angles(self) -> list[Tuple[float, float, float]]:
        """Sample camera angles for multi-view rendering (stochastic EOT).

        A `coverage_fraction` of the views per range is drawn uniformly over the full range;
        the rest follow the default sampler.
        """
        angles = []
        n_cov = round(self.k_angles * self.coverage_fraction)
        for (
            orbit_x_min, orbit_x_max,
            orbit_y_min, orbit_y_max,
            orbit_z_min, orbit_z_max,
        ) in self.camera_angles:
            cov_mode = "edge" if self.coverage_edge_beta > 0 else "uniform"
            for i in range(self.k_angles):
                samp = cov_mode if i < n_cov else None  # first n_cov broad; rest gaussian default
                orbit_x = self._sample_angle(orbit_x_min, orbit_x_max, sampling=samp)
                orbit_y = self._sample_angle(orbit_y_min, orbit_y_max, sampling=samp)
                orbit_z = self._sample_angle(orbit_z_min, orbit_z_max, sampling=samp)
                angles.append((orbit_x, orbit_y, orbit_z))
        return angles

    def render_with_modifications(
        self,
        orbit_cam: Optional[Tuple[float, float, float]] = None,
        params: "dict[str, torch.Tensor] | None" = None,
    ) -> torch.Tensor:
        """Render the frame with the current optimized parameters; returns an (H, W, C) tensor."""
        # Shallow copy; optimized attributes are reassigned (never mutated in place), so self.gaussians is untouched.
        gaussians = shallow_copy(self.gaussians)

        if orbit_cam is not None:
            self._apply_orbit(orbit_cam)

        # `params` optionally overrides the optimized accessory attributes (used for init-parameter anchors).
        def _val(name: str, live: "torch.Tensor | None") -> "torch.Tensor | None":
            return live if params is None else params.get(name)

        # Per-splat positions plus the whole-asset offset (live render only; anchors are rendered at
        # init, where the offset is zero).
        _xyz_v = _val("xyz", self.acc_xyz)
        _offset = self.acc_offset if params is None else None
        if (self.optimize_position and _xyz_v is not None) or _offset is not None:
            xyz = gaussians._xyz.clone()
            base = _xyz_v if (self.optimize_position and _xyz_v is not None) else xyz[self.accessory_mask]
            xyz[self.accessory_mask] = base if _offset is None else base + _offset
            gaussians._xyz = xyz

        _feat_v = _val("features", self.acc_features)
        if self.optimize_color and _feat_v is not None:
            features = get_targeted_features(gaussians, self.sh_block).clone()
            features[self.accessory_mask] = _feat_v
            set_targeted_features(gaussians, self.sh_block, features)

        _scal_v = _val("scaling", self.acc_scaling)
        if self.optimize_scale and _scal_v is not None:
            scaling = gaussians._scaling.clone()
            scaling[self.accessory_mask] = _scal_v
            gaussians._scaling = scaling
        _rot_v = _val("rotation", self.acc_rotation)
        if self.optimize_rotation and _rot_v is not None:
            rotation = gaussians._rotation.clone()
            rotation[self.accessory_mask] = _rot_v
            gaussians._rotation = rotation
        _opac_v = _val("opacity", self.acc_opacity)
        if self.optimize_opacity and _opac_v is not None:
            opacity = gaussians._opacity.clone()
            opacity[self.accessory_mask] = _opac_v
            gaussians._opacity = opacity

        rgb = render_single_frame(gaussians, self.root_cam, self.pipeline)

        if orbit_cam is not None:
            self._unapply_orbit(orbit_cam)

        return rgb

    def _compute_fr_loss_single(self, rgb_hwc: torch.Tensor) -> torch.Tensor:
        """Face recognition loss for a single view (mean similarity across selected embedders)."""
        similarities = self._compute_similarity_map(rgb_hwc)
        return torch.stack(list(similarities.values())).mean()

    def _compute_fr_impersonation_loss(self, rgb_hwc: torch.Tensor) -> torch.Tensor:
        """Compute impersonation loss (1 - cos to target) for a single view."""
        losses = []
        for runtime in self.fr_runtimes:
            model = cast(Callable[[torch.Tensor], torch.Tensor], runtime.model)
            emb = model(rgb_hwc)
            target_emb = self.fr_target_embeddings[runtime.model_key]
            losses.append(
                1.0 - torch.cosine_similarity(emb, target_emb.expand_as(emb), dim=1).mean()
            )
        return torch.stack(losses).mean()

    def _apply_input_diversity(self, rgb_hwc: torch.Tensor) -> torch.Tensor:
        """Random resize+pad, Gaussian blur, and brightness jitter (all differentiable)."""
        x = rgb_hwc.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        _, C, H, W = x.shape

        # Random resize + pad back (DI-FGSM core transform)
        scale = random.uniform(0.9, 1.0)
        h_new = max(1, int(H * scale))
        w_new = max(1, int(W * scale))
        x = F.interpolate(x, size=(h_new, w_new), mode="bilinear", align_corners=False)
        pad_t = random.randint(0, H - h_new)
        pad_l = random.randint(0, W - w_new)
        x = F.pad(x, (pad_l, W - w_new - pad_l, pad_t, H - h_new - pad_t))

        # Random Gaussian blur (p=0.5, σ ~ U[0.5, 1.5])
        if random.random() < 0.5:
            sigma = random.uniform(0.5, 1.5)
            k = max(3, 2 * int(2 * sigma) + 1)
            coords = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
            kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
            kernel_1d = kernel_1d / kernel_1d.sum()
            kh = kernel_1d.view(1, 1, k, 1).expand(C, 1, k, 1)
            kw = kernel_1d.view(1, 1, 1, k).expand(C, 1, 1, k)
            x = F.conv2d(x, kh, padding=(k // 2, 0), groups=C)
            x = F.conv2d(x, kw, padding=(0, k // 2), groups=C)

        # Random brightness (p=0.5, factor ~ U[0.9, 1.1])
        if random.random() < 0.5:
            x = torch.clamp(x * random.uniform(0.9, 1.1), 0.0, 1.0)

        return x.squeeze(0).permute(1, 2, 0)  # (H, W, C)

    def _ac_slice(self) -> "tuple[slice, slice, slice] | None":
        """Index of the AC coefficients inside `acc_features`, or None if absent or the AC rate equals the DC rate."""
        if self.acc_features is None or abs(self._ac_lr_factor - 1.0) < 1e-12:
            return None
        if self.sh_block == "DCAC":
            return (slice(None), slice(1, None), slice(None))
        if self.sh_block == "AC":
            return (slice(None), slice(None), slice(None))
        return None

    def _fr_driven_params(self) -> list[torch.nn.Parameter]:
        """Params driven by the FR loss: color first, then the other selected DOF in fixed order."""
        params: list[torch.nn.Parameter] = []
        for param in (
            self.acc_features,
            self.acc_xyz,
            self.acc_scaling,
            self.acc_rotation,
            self.acc_opacity,
            self.acc_offset,
        ):
            if param is not None:
                params.append(param)
        return params

    def _fr_driven_param_labels(self) -> list[str]:
        """Block labels aligned with _fr_driven_params (for per-block gradient diagnostics)."""
        return [
            "color" if p is self.acc_features
            else "position" if p is self.acc_xyz
            else "scale" if p is self.acc_scaling
            else "rot" if p is self.acc_rotation
            else "opacity" if p is self.acc_opacity
            else "offset" if p is self.acc_offset
            else "?"
            for p in self._fr_driven_params()
        ]

    def _scale_barrier_loss(self) -> torch.Tensor:
        """One-sided soft barrier on scale outliers relative to the field's own median.

            anomaly = log(scale) - median(log(scale))   (median detached)
            loss    = weight * relu(anomaly - band)^2, summed over splats

        Coherent whole-field growth moves the median and is not penalized.
        """
        if self.scale_barrier_weight <= 0.0 or self.acc_scaling is None:
            return torch.zeros((), device=self.device)
        median = self.acc_scaling.detach().median()
        anomaly = self.acc_scaling - median  # (Nacc, 3) deviation from the field's own median
        excess = (anomaly - self.scale_barrier_band).clamp_min(0.0)
        return self.scale_barrier_weight * (excess ** 2).sum()

    def _scale_barrier_stats(self) -> "tuple[float, int, float]":
        """Detached (loss, n_axes_over_band, max_anomaly) of the scale barrier, for monitoring."""
        if self.scale_barrier_weight <= 0.0 or self.acc_scaling is None:
            return 0.0, 0, 0.0
        with torch.no_grad():
            median = self.acc_scaling.median()
            anomaly = self.acc_scaling - median
            excess = (anomaly - self.scale_barrier_band).clamp_min(0.0)
            loss_val = float((self.scale_barrier_weight * (excess ** 2).sum()).item())
            n_over = int((excess > 0).sum().item())
            max_anomaly = float(anomaly.max().item())
        return loss_val, n_over, max_anomaly

    def _apply_tv_gradient(self, step: int = 0) -> None:
        """Inject a joint-normalized graph-TV gradient into each active accessory DOF's `.grad`.

        Each attribute's TV gradient comes from autograd.grad (TV depends only on the parameter),
        then one scalar normalizes all active blocks together and `lambda_tv` scales the result.
        Rotation uses quaternion sign alignment since q and -q are the same rotation.
        """
        if self.lambda_tv <= 0.0 or self._tv_edges is None:
            return None
        active_params: list[torch.nn.Parameter] = []
        grads: list[torch.Tensor] = []
        for param, active, quat in (
            (self.acc_features, self.optimize_color, False),
            (self.acc_xyz, self.optimize_position, False),
            (self.acc_scaling, self.optimize_scale, False),
            (self.acc_rotation, self.optimize_rotation, True),
            (self.acc_opacity, self.optimize_opacity, False),
        ):
            if not active or param is None:
                continue
            loss = graph_tv_loss(self._tv_edges, param, quat_sign_align=quat)
            if not loss.requires_grad:
                continue
            (grad,) = torch.autograd.grad(loss, param)
            active_params.append(param)
            grads.append(grad)
        if not grads:
            return None
        joint_norm = torch.sqrt(sum(torch.linalg.vector_norm(g) ** 2 for g in grads))
        tv_factor = self._update_pull_factor("tv", float(joint_norm.item()), step)
        for param, grad in zip(active_params, grads):
            scaled = (self.lambda_tv * tv_factor * grad / (joint_norm + 1e-8)).detach()
            if param.grad is None:
                param.grad = scaled.clone()
            else:
                param.grad = param.grad + scaled
        return float(joint_norm.item())

    def _apply_style_gradient(
        self,
        style_drive_loss: "torch.Tensor | None",
        content_loss: "torch.Tensor | None",
        free_graph: bool = False,
        style_dir_loss: "torch.Tensor | None" = None,
        style_patch_loss: "torch.Tensor | None" = None,
        want_split: bool = False,
        step: int = 0,
    ) -> dict[str, float]:
        """Inject the style-drive (CLIP) and content (VGG) gradients into each active DOF's `.grad`.

        Each term is joint-normalized across blocks (one scalar per term) and scaled by
        `lambda_style` / `lambda_vgg` and its pull factor. VGG is back-propagated first and CLIP
        last; with `free_graph=True` the last backward frees the shared render graph to limit
        peak memory (gradient values are unaffected).

        Returns the raw (pre-normalization) joint gradient norm of each term computed. The raw
        norm is recorded even when the term's weight is 0; injection is skipped for weight <= 0.
        """
        active = [
            p
            for p in (
                self.acc_features,
                self.acc_xyz,
                self.acc_scaling,
                self.acc_rotation,
                self.acc_opacity,
                self.acc_offset,
            )
            if p is not None
        ]
        raw_norms: dict[str, float] = {}
        self._last_style_block_grads = {}
        if not active:
            return raw_norms

        def _grad(loss: torch.Tensor, retain: bool) -> list[torch.Tensor]:
            gs = torch.autograd.grad(loss, active, retain_graph=retain, allow_unused=True)
            return [g if g is not None else torch.zeros_like(p) for g, p in zip(gs, active)]

        def _jn(grads: list[torch.Tensor]) -> torch.Tensor:
            return torch.sqrt(sum(torch.linalg.vector_norm(g) ** 2 for g in grads))

        # Splitting dir/patch for monitoring needs the graph for extra backwards, so it is not freed here.
        do_free = free_graph and not want_split
        can_split = (
            want_split
            and style_dir_loss is not None
            and style_patch_loss is not None
            and torch.is_tensor(style_dir_loss)
            and style_dir_loss.requires_grad
        )
        # VGG first, CLIP last (see docstring).
        terms = [
            (name, loss, weight)
            for name, loss, weight in (
                ("vgg", content_loss, self.lambda_vgg),
                ("style", style_drive_loss, self.lambda_style),
            )
            if loss is not None and torch.is_tensor(loss) and loss.requires_grad
        ]
        for idx, (name, loss, weight) in enumerate(terms):
            is_last = idx == len(terms) - 1
            retain = not (is_last and do_free)
            if name == "style" and can_split:
                # Two backwards (dir, patch); their lambda-mix equals one backward of the combined loss
                # and exposes each channel's raw pull.
                g_dir = _grad(style_dir_loss, retain=True)
                g_patch = _grad(style_patch_loss, retain=retain)
                raw_norms["style_dir"] = float(_jn(g_dir).item())
                raw_norms["style_patch"] = float(_jn(g_patch).item())
                grads = [
                    self.lambda_clip_dir * a + self.lambda_clip_patch * b
                    for a, b in zip(g_dir, g_patch)
                ]
            else:
                grads = _grad(loss, retain=retain)
            # Detached per-block grads (aligned with _fr_driven_params) for the monitor.
            self._last_style_block_grads[name] = [g.detach() for g in grads]
            joint_norm = _jn(grads)
            raw_norms[name] = float(joint_norm.item())
            if weight <= 0.0:
                continue
            # Pull-scaling: scale each term's step by its EMA-smoothed raw pull relative to its init baseline.
            if name == "style":
                term_factor = self._update_style_pull_factor(float(joint_norm.item()), step)
            elif name == "vgg":
                term_factor = self._update_pull_factor("vgg", float(joint_norm.item()), step)
            else:
                term_factor = 1.0
            for param, grad in zip(active, grads):
                scaled = (weight * term_factor * grad / (joint_norm + 1e-8)).detach()
                if param.grad is None:
                    param.grad = scaled.clone()
                else:
                    param.grad = param.grad + scaled
        return raw_norms

    def _update_style_pull_factor(self, M: float, step: int) -> float:
        """Update the style pull factor EMA(M_style)/b_style (1.0 during calibration)."""
        a = self.pull_ema_alpha
        self._style_pull_ema = M if self._style_pull_ema is None else a * self._style_pull_ema + (1.0 - a) * M
        ema = self._style_pull_ema
        self._style_pull_M = M
        if self._style_pull_baseline is None:
            if step >= self.pull_calib_start:
                self._style_pull_accum.append(ema)
            if step >= self.pull_calib_end - 1 and self._style_pull_accum:
                self._style_pull_baseline = sum(self._style_pull_accum) / len(self._style_pull_accum)
            self._style_pull_factor = 1.0
        else:
            self._style_pull_factor = ema / (self._style_pull_baseline + 1e-12)
        return self._style_pull_factor

    def _update_pull_factor(self, key: str, M: float, step: int) -> float:
        """Generic per-key (VGG/TV) pull factor EMA(M)/baseline (1.0 during calibration)."""
        s = self._pull_state.setdefault(
            key, {"baseline": None, "ema": None, "accum": [], "factor": 1.0, "M": None}
        )
        a = self.pull_ema_alpha
        s["ema"] = M if s["ema"] is None else a * s["ema"] + (1.0 - a) * M
        s["M"] = M
        if s["baseline"] is None:
            if step >= self.pull_calib_start:
                s["accum"].append(s["ema"])
            if step >= self.pull_calib_end - 1 and s["accum"]:
                s["baseline"] = sum(s["accum"]) / len(s["accum"])
            s["factor"] = 1.0
        else:
            s["factor"] = s["ema"] / (s["baseline"] + 1e-12)
        return s["factor"]

    @staticmethod
    def _grad_interaction(
        g_fr: torch.Tensor, g_style: torch.Tensor
    ) -> tuple[float | None, float | None]:
        """FR-vs-style interaction on one DOF block: (align, coloc).

        align = cos(g_fr, g_style); coloc = Pearson r of per-Gaussian |g_fr| vs |g_style|.
        Returns (None, None) if either gradient is ~0.
        """
        gf, gs = g_fr.reshape(-1), g_style.reshape(-1)
        if torch.linalg.vector_norm(gf) < 1e-12 or torch.linalg.vector_norm(gs) < 1e-12:
            return None, None
        align = float(torch.cosine_similarity(gf.unsqueeze(0), gs.unsqueeze(0), dim=1).item())
        mf = torch.linalg.vector_norm(g_fr.reshape(g_fr.shape[0], -1), dim=1)
        ms = torch.linalg.vector_norm(g_style.reshape(g_style.shape[0], -1), dim=1)
        mfc, msc = mf - mf.mean(), ms - ms.mean()
        den = torch.linalg.vector_norm(mfc) * torch.linalg.vector_norm(msc)
        coloc = float((torch.dot(mfc, msc) / den).item()) if den > 1e-12 else None
        return align, coloc

    def _accessory_crop_hit_rate(self, threshold: float = 0.02) -> float | None:
        """Fraction of random patch-loss crops that overlap the accessory's 2D footprint.

        Computed once at the frontal init state from the footprint (render minus accessory-suppressed
        render) and an integral image over valid crop positions.
        """
        if self._acc_crop_hit_rate is not None:
            return self._acc_crop_hit_rate
        if self.clip_loss is None:
            return None
        crop = int(self.clip_loss.crop_size)
        with torch.no_grad():
            full = render_single_frame(self.gaussians, self.root_cam, self.pipeline)
            no_acc = render_without_accessory(
                self.gaussians, self.accessory_mask, self.root_cam, self.pipeline
            )
        footprint = ((full - no_acc).abs().sum(dim=-1) > threshold).float()  # (H, W)
        H, W = footprint.shape
        if H < crop or W < crop:
            self._acc_crop_hit_rate = 0.0
            return 0.0
        integral = F.pad(footprint.cumsum(0).cumsum(1), (1, 0, 1, 0))  # (H+1, W+1)
        ys, xs = H - crop + 1, W - crop + 1
        window = (
            integral[crop : crop + ys, crop : crop + xs]
            - integral[0:ys, crop : crop + xs]
            - integral[crop : crop + ys, 0:xs]
            + integral[0:ys, 0:xs]
        )  # (ys, xs): footprint-pixel count in each candidate crop
        self._acc_crop_hit_rate = float((window > 0).float().mean().item())
        return self._acc_crop_hit_rate

    def _accessory_crop_positions(
        self,
        pose: "tuple[float, float, float] | None",
        threshold: float = 0.02,
        full: "torch.Tensor | None" = None,
    ) -> "torch.Tensor | None":
        """(top, left) origins of every crop window covering >= _PATCH_CROP_COVERAGE_FLOOR of the accessory footprint at `pose`."""
        if self.clip_loss is None:
            return None
        crop = int(self.clip_loss.crop_size)
        with torch.no_grad():
            # `full` may be supplied by the caller (the anchor render at this pose) to avoid a second render.
            if full is None:
                full = self.render_with_modifications(orbit_cam=pose, params=self._anchor_init)
            if pose is not None:
                self._apply_orbit(pose)
            try:
                # The accessory-suppressed render depends only on the frozen avatar and the pose.
                no_acc = render_without_accessory(
                    self.gaussians, self.accessory_mask, self.root_cam, self.pipeline
                )
            finally:
                if pose is not None:
                    self._unapply_orbit(pose)
        footprint = ((full - no_acc).abs().sum(dim=-1) > threshold).float()  # (H, W)
        H, W = footprint.shape
        if H < crop or W < crop:
            return None
        integral = F.pad(footprint.cumsum(0).cumsum(1), (1, 0, 1, 0))  # (H+1, W+1)
        ys, xs = H - crop + 1, W - crop + 1
        window = (
            integral[crop : crop + ys, crop : crop + xs]
            - integral[0:ys, crop : crop + xs]
            - integral[crop : crop + ys, 0:xs]
            + integral[0:ys, 0:xs]
        )  # (ys, xs): footprint-pixel count in each candidate crop
        valid = window > (_PATCH_CROP_COVERAGE_FLOOR * crop * crop)
        if int(valid.sum().item()) == 0:
            valid = window > 0  # fall back to any overlap (tiny/thin accessory)
        if int(valid.sum().item()) == 0:
            return None
        # (K, 2) long tensor of (row=top, col=left); move to CPU (indexed on CPU in _make_crops).
        return valid.nonzero(as_tuple=False).to(torch.long).cpu()

    def _anchor_for(self, pose: "tuple[float, float, float]") -> dict:
        """Appearance reference at `pose`, rendered from the accessory parameters at init.

        Returns {"clip": content-crop features, "clip_full": full-frame features, "vgg": {layer: map},
        "bbox": content bbox, "crop": (K, 2) patch-crop origins}, all detached and read-only. The
        directional term uses the content-cropped encoding; the patch term uses the full-frame one.
        """
        assert self.clip_loss is not None and self.vgg is not None
        with torch.no_grad():
            init_hwc = self.render_with_modifications(orbit_cam=pose, params=self._anchor_init)
            init_chw = init_hwc.permute(2, 0, 1)
            # Patch-crop origins are in full-frame coordinates, so they use the uncropped frame.
            crop_pos = self._accessory_crop_positions(pose, full=init_hwc)
            bbox = self._content_bbox_from_render(init_hwc)
            init_chw_c = _crop_chw(init_chw, bbox)
            clip_feat = self.clip_loss.compute_source_features(init_chw_c)
            clip_feat_full = self.clip_loss.compute_source_features(init_chw)
            vgg_feat = {k: v.detach() for k, v in self.vgg(init_chw_c).items()}
        return {
            "clip": clip_feat,
            "clip_full": clip_feat_full,
            "vgg": vgg_feat,
            "bbox": bbox,
            "crop": crop_pos,
        }

    def _content_bbox_from_render(
        self, hwc: torch.Tensor, threshold: float = 0.02
    ) -> "tuple[int, int, int, int] | None":
        """Padded bbox (top, left, h, w) of the non-white avatar region of a (H, W, C) render, or None if all white."""
        with torch.no_grad():
            nonwhite = (hwc - 1.0).abs().sum(dim=-1) > threshold  # (H, W)
            H, W = nonwhite.shape
            rows = torch.any(nonwhite, dim=1)
            cols = torch.any(nonwhite, dim=0)
            if not bool(rows.any()) or not bool(cols.any()):
                return None
            ys = torch.where(rows)[0]
            xs = torch.where(cols)[0]
            top, bot = int(ys[0].item()), int(ys[-1].item())
            left, right = int(xs[0].item()), int(xs[-1].item())
            py = int(_CONTENT_BBOX_MARGIN * (bot - top + 1))
            px = int(_CONTENT_BBOX_MARGIN * (right - left + 1))
            top = max(0, top - py)
            left = max(0, left - px)
            bot = min(H - 1, bot + py)
            right = min(W - 1, right + px)
        return (top, left, bot - top + 1, right - left + 1)

    def _merge_fr_gradient(
        self,
        params: Sequence[torch.nn.Parameter],
        gradients: "torch.Tensor | Sequence[torch.Tensor]",
    ) -> None:
        """Inject the lambda-weighted FR gradient into each FR-driven param's .grad, scaled by the uniform factor self._fr_pull_factor."""
        grad_seq = (gradients,) if torch.is_tensor(gradients) else tuple(gradients)
        self._fr_gfr_norm = float(
            torch.sqrt(sum(torch.linalg.vector_norm(g) ** 2 for g in grad_seq if g is not None)).item()
        )
        for param, grad in zip(params, grad_seq):
            if param is None or grad is None:
                continue
            scaled = (self.lambda_fr * self._fr_pull_factor * grad).detach()
            if param.grad is None:
                param.grad = scaled.clone()
            else:
                param.grad = param.grad + scaled

    def _update_fr_pull_factor(self, fr_result, step: int) -> None:
        """Set self._fr_pull_factor = M_fr / b_fr.

        M_fr is the loss-weighted mean raw per-surrogate gradient norm, EMA-smoothed (pull_ema_alpha);
        b_fr is the mean smoothed M over the calibration window. The factor is 1.0 during calibration.
        """
        diag = fr_result.diagnostics
        w = diag.weights or {}
        rn = diag.raw_norms or {}
        if w:
            M = float(sum(w.get(k, 0.0) * rn.get(k, 0.0) for k in rn))
        elif rn:
            M = float(sum(rn.values()) / len(rn))
        else:
            M = 0.0
        self._fr_pull_M = M
        # EMA-smooth M before it drives the factor (filters per-step sampling noise).
        a = self.pull_ema_alpha
        self._fr_pull_ema = M if self._fr_pull_ema is None else a * self._fr_pull_ema + (1.0 - a) * M
        ema = self._fr_pull_ema
        if self._fr_pull_baseline is None:
            if step >= self.pull_calib_start:
                self._fr_pull_accum.append(ema)
            if step >= self.pull_calib_end - 1 and self._fr_pull_accum:
                self._fr_pull_baseline = sum(self._fr_pull_accum) / len(self._fr_pull_accum)
            self._fr_pull_factor = 1.0
        else:
            self._fr_pull_factor = ema / (self._fr_pull_baseline + 1e-12)

    def _setup_optimizer(self) -> torch.optim.Adam | None:
        """Setup Adam optimizer with parameter groups; None if no DOF is selected."""
        params = []
        self._position_group_idx: int | None = None
        if self.optimize_position and self.acc_xyz is not None:
            self._position_group_idx = len(params)
            params.append({"params": [self.acc_xyz], "lr": self.lr_position})
        if self.optimize_offset and self.acc_offset is not None:
            params.append({"params": [self.acc_offset], "lr": self.lr_offset})
        if self.optimize_color and self.acc_features is not None:
            params.append({"params": [self.acc_features], "lr": self.lr_color})
        # Learning rates for scaling, rotation and opacity (configurable).
        if self.optimize_scale and self.acc_scaling is not None:
            params.append({"params": [self.acc_scaling], "lr": self.lr_scale})
        if self.optimize_rotation and self.acc_rotation is not None:
            params.append({"params": [self.acc_rotation], "lr": self.lr_rotation})
        if self.optimize_opacity and self.acc_opacity is not None:
            params.append({"params": [self.acc_opacity], "lr": self.lr_opacity})
        return torch.optim.Adam(params) if params else None

    def _position_lr_at(self, step: int) -> float:
        """CLIPGaussian-style exponential decay: lr_init → lr_final over `iterations` steps."""
        if self.iterations <= 1 or self.lr_position == self.lr_position_final:
            return self.lr_position
        ratio = self.lr_position_final / self.lr_position
        progress = min(step, self.iterations - 1) / (self.iterations - 1)
        return self.lr_position * (ratio ** progress)

    def run(self) -> None:
        """Execute the KENT optimization loop."""
        optimizer = self._setup_optimizer()

        avatar_id = self._avatar_output_id()
        run_output_dir = self._run_output_dir()
        run_output_dir.mkdir(parents=True, exist_ok=True)
        # Per-subject metadata/monitor/failure logs live under avatars/<avatar_id>/ so subjects
        # sharing a run dir do not clobber each other.
        subject_dir = run_output_dir / "avatars" / avatar_id
        subject_dir.mkdir(parents=True, exist_ok=True)

        if self.fr_ensemble_config.debug:
            debug_dir = subject_dir / "debug"
            debug_dir.mkdir(exist_ok=True)
            (debug_dir / "fr_diagnostics.jsonl").unlink(missing_ok=True)

        metadata = {
            "seed": self.seed,
            "optimize_target": self.optimize_target,
            "sh_block": self.sh_block,
            "optimize_position": self.optimize_position,
            "optimize_color": self.optimize_color,
            "optimize_scale": self.optimize_scale,
            "optimize_rotation": self.optimize_rotation,
            "optimize_opacity": self.optimize_opacity,
            "iterations": self.iterations,
            "lr_position": self.lr_position,
            "lr_position_final": self.lr_position_final,
            "lr_offset": self.lr_offset,
            "lr_color": self.lr_color,
            "lr_ac": self.lr_ac,
            "lr_scale": self.lr_scale,
            "lr_rotation": self.lr_rotation,
            "lr_opacity": self.lr_opacity,
            "lambda_fr": self.lambda_fr,
            "lambda_clip_dir": self.lambda_clip_dir,
            "lambda_clip_patch": self.lambda_clip_patch,
            "lambda_style": self.lambda_style,
            "lambda_vgg": self.lambda_vgg,
            "fr_smooth_steps": self.fr_smooth_steps,
            "fr_smooth_alpha": self.fr_smooth_alpha,
            "deform_smooth_steps": self.deform_smooth_steps,
            "deform_smooth_alpha": self.deform_smooth_alpha,
            "scale_barrier_weight": self.scale_barrier_weight,
            "scale_barrier_band": self.scale_barrier_band,
            "lambda_tv": self.lambda_tv,
            "tv_knn": self.tv_knn,
            "style_prompt": self.style_prompt,
            "style_image": self.style_image,
            "object_prompt": self.object_prompt,
            "clip_anchor_image_path": self.clip_anchor_image_path,
            "n_anchor_poses": self.n_anchor_poses,
            "anchor_mode": self.anchor_mode,
            "anchor_sampling": self.anchor_sampling,
            "k_angles": self.k_angles,
            # Live knobs selecting the EOT measure.
            "coverage_fraction": self.coverage_fraction,
            "coverage_edge_beta": self.coverage_edge_beta,
            "random_init_accessory": self.random_init_accessory,
            "camera_sampling": self.camera_sampling,
            "camera_angle_std_scale": self.camera_angle_std_scale,
            "embedder_model_ids": [runtime.model_key for runtime in self.fr_runtimes],
            "embedder_checkpoint_paths": {
                runtime.model_key: runtime.checkpoint_path
                for runtime in self.fr_runtimes
            },
            "preprocess_hashes": {
                runtime.model_key: runtime.preprocess_hash
                for runtime in self.fr_runtimes
            },
            "normalization_epsilon": self.fr_ensemble_config.normalization_epsilon,
            "low_norm_threshold": self.fr_ensemble_config.low_norm_threshold,
            "loss_weight_ema": self.fr_ensemble_config.loss_weight_ema,
            "fr_weight_floor": self.fr_ensemble_config.weight_floor,
            "fr_weight_by_margin": self.fr_ensemble_config.weight_by_margin,
            "fr_debug": self.fr_ensemble_config.debug,
            "epsilon_color": self.epsilon_color,
            "epsilon_scale": self.epsilon_scale,
            "checkpoint_every": self.checkpoint_every,
            "checkpoint_steps": list(self.checkpoint_steps),
            "monitor_every": self.monitor_every,
            "source_image_sha256": sha256_file(Path(self.target_image_path)),
            "input_diversity": self.input_diversity,
            "impersonation_mode": self.impersonation_mode,
            "synthetic_impersonation_target": self.synthetic_impersonation_target,
            "impersonation_target_image_path": self.target_identity_image_path,
            "impersonation_target_image_paths": self.target_identity_image_paths,
            "impersonation_target_sha256": (
                sha256_file(Path(self.target_identity_image_path))
                if self.target_identity_image_path is not None
                else None
            ),
        }
        write_json(subject_dir / "run_metadata.json", metadata)

        def _abort_on_face_failure(
            step: int | str,
            error: FaceNotDetectedError,
        ) -> NoReturn:
            append_jsonl(
                subject_dir / "failure_events.jsonl",
                {
                    "step": step,
                    "event": "face_detection_failure",
                    "message": str(error),
                },
            )
            raise RuntimeError(
                "Aborting run due to face detection/alignment failure."
            ) from error

        with torch.no_grad():
            baseline_rgb = self.render_with_modifications()
            try:
                baseline_sims = self._compute_similarity_map(baseline_rgb)
            except FaceNotDetectedError as error:
                _abort_on_face_failure("baseline", error)
            baseline_sim = torch.stack(list(baseline_sims.values())).mean().item()
        console.print(f"Baseline similarity: [yellow]{baseline_sim:.4f}[/yellow]")

        # Optional fallback source CLIP features from an external anchor image (per-view anchors take precedence).
        source_clip_features = self.source_clip_features

        targets_str = []
        if self.optimize_position:
            targets_str.append("position")
        if self.optimize_color:
            targets_str.append("color")
        details = [f"targets=[bold]{'+'.join(targets_str)}[/bold]"]
        if self.optimize_color:
            details.append(f"sh={self.sh_block}")
        if self.epsilon_color is not None:
            details.append(f"ε={self.epsilon_color}")
        if self.epsilon_scale is not None:
            details.append(f"ε_scale={self.epsilon_scale}x")
        if self.clip_loss is not None:
            details.append("CLIP=on")
        if self.lambda_fr > 0:
            _fr_names = [
                "color" if p is self.acc_features
                else "position" if p is self.acc_xyz
                else "scale" if p is self.acc_scaling
                else "rot" if p is self.acc_rotation
                else "opacity" if p is self.acc_opacity
                else "?"
                for p in self._fr_driven_params()
            ]
            details.append(f"FR_drives=[bold]{'+'.join(_fr_names)}[/bold]")
        console.print(Rule(f"[bold]Optimizing[/bold]  [dim]{self.iterations} steps · {'  ·  '.join(details)}[/dim]", style="cyan"))

        pbar = tqdm(total=self.iterations, desc="KENT", unit="step")

        # Face detection can fail when the accessory occludes the face; resample views and retry before aborting.
        MAX_FACE_RETRIES = 3

        for step in range(self.iterations):
            if optimizer is not None:
                # Exponential position LR decay.
                if self._position_group_idx is not None:
                    optimizer.param_groups[self._position_group_idx]["lr"] = self._position_lr_at(step)
                optimizer.zero_grad()

            for retry_idx in range(MAX_FACE_RETRIES + 1):
                try:
                    # 1) Sample views, build their appearance references under no_grad, then render with
                    # gradients. In `lattice` mode views are restricted to precomputed poses; in `exact` mode
                    # the configured sampler runs and references are built per pose.
                    if self.clip_loss is not None and self.anchor_mode == "lattice" and self.clip_anchor_features:
                        angles = self._sample_anchor_poses()
                    else:
                        angles = self._sample_camera_angles()

                    step_anchors: dict[tuple[float, float, float], dict] | None = None
                    if self.clip_loss is not None and self.vgg is not None and self.anchor_mode == "exact":
                        # A pose with an empty accessory footprint cannot feed the constrained patch loss, so it is
                        # redrawn (bounded; fails if the accessory is invisible everywhere).
                        MAX_DEGENERATE_POSE_REDRAWS = 20
                        step_anchors = {}
                        _resampled: list[tuple[float, float, float]] = []
                        for angle in angles:
                            for _ in range(MAX_DEGENERATE_POSE_REDRAWS + 1):
                                if angle not in step_anchors:
                                    step_anchors[angle] = self._anchor_for(angle)
                                if step_anchors[angle]["crop"] is not None:
                                    break
                                step_anchors.pop(angle)  # degenerate reference; discard
                                angle = self._sample_camera_angles()[0]
                                console.print(
                                    f"[dim]Redrew degenerate pose (empty accessory footprint) "
                                    f"→ {tuple(round(a, 3) for a in angle)}[/dim]"
                                )
                            else:
                                raise RuntimeError(
                                    f"No accessory-overlapping patch-crop window after "
                                    f"{MAX_DEGENERATE_POSE_REDRAWS} pose redraws — the accessory "
                                    f"footprint appears empty at every sampled view."
                                )
                            _resampled.append(angle)
                        angles = _resampled

                    render_cache: dict[tuple[float, float, float], torch.Tensor] = {}
                    for angle in angles:
                        render_cache[angle] = self.render_with_modifications(orbit_cam=angle)

                    # One face detection per rendered view, shared across surrogates; skipped under
                    # input_diversity, which shifts the face per surrogate and needs re-detection.
                    view_detections: dict[tuple[float, float, float], FaceDetection | None] | None = None
                    if not self.input_diversity:
                        view_detections = {
                            angle: detect_face_for_embed(render_cache[angle], self._shared_detector)
                            for angle in angles
                        }

                    # 2) FR ensemble gradient before the aux backward. Gated on FR-driven params
                    # (not optimize_color) since FR drives every optimized DOF.
                    agg_sim = 0.0
                    step_sims: dict[str, float] = {}
                    fr_result = None  # defined before step 2 so the monitor block is safe when lambda_fr=0
                    if self.lambda_fr > 0 and len(self._fr_driven_params()) > 0:

                        def view_loss_fn(
                            surrogate_key: str,
                            views: Sequence[tuple[float, float, float]],
                        ) -> list[torch.Tensor]:
                            runtime = self.fr_runtime_by_key[surrogate_key]
                            model = cast(FaceEmbedder, runtime.model)

                            # Standard path: batch all views in one backbone forward pass.
                            imgs = [
                                self._apply_input_diversity(render_cache[v]) if self.input_diversity else render_cache[v]
                                for v in views
                            ]
                            detections_arg = (
                                [view_detections[v] for v in views]
                                if view_detections is not None
                                else None
                            )
                            embs = model.embed_batch(imgs, detections=detections_arg)
                            losses = []
                            for view, emb in zip(views, embs):
                                if emb is None:
                                    raise FaceNotDetectedError("No face detected in rendered view for FR loss.")
                                if self.impersonation_mode:
                                    target_emb = self.fr_target_embeddings[surrogate_key]
                                    losses.append(
                                        1.0 - torch.cosine_similarity(emb, target_emb.expand_as(emb), dim=1).mean()
                                    )
                                else:
                                    ref_emb = self.fr_reference_embeddings[surrogate_key]
                                    sim = torch.cosine_similarity(emb, ref_emb.expand_as(emb), dim=1).mean()
                                    losses.append(sim)
                            return losses

                        # Skip the FR ensemble when lambda_fr=0; acc_features.grad then comes only from the style backward.
                        fr_result = None
                        if self.lambda_fr > 0:
                            fr_params = self._fr_driven_params()
                            fr_result = compute_ensemble_gradient(
                                config=self.fr_ensemble_config,
                                surrogate_keys=self.fr_ensemble_config.surrogate_keys,
                                trainable_param=tuple(fr_params),
                                views=angles,
                                view_loss_fn=view_loss_fn,
                                state=self.fr_ensemble_state,
                                param_labels=self._fr_driven_param_labels(),
                            )
                            fr_grads = fr_result.gradient
                            # An exactly-zero raw gradient means the block is graph-disconnected (a bug), unlike a small nonzero one.
                            if fr_result.diagnostics.disconnected_blocks:
                                for _surr, _blocks in fr_result.diagnostics.disconnected_blocks.items():
                                    console.print(
                                        f"[bold red]⚠ DISCONNECTED GRADIENT[/bold red] step={step} "
                                        f"surrogate={_surr} block(s)={','.join(_blocks)}: raw gradient "
                                        f"is EXACTLY zero, not just small — likely a graph-breaking bug."
                                    )
                            if self._fr_graph_L is not None and self.fr_smooth_steps > 0:
                                # Low-pass each FR-driven param's gradient over the accessory graph; the style gradient is left unsmoothed.
                                fr_grads = tuple(
                                    smooth_grad_over_graph(
                                        g, self._fr_graph_L, self.fr_smooth_alpha, self.fr_smooth_steps
                                    )
                                    for g in fr_grads
                                )
                            self._update_fr_pull_factor(fr_result, step)
                            self._merge_fr_gradient(fr_params, fr_grads)
                            agg_sim = fr_result.loss.item()
                            step_sims = fr_result.diagnostics.per_surrogate_losses

                            if self.fr_ensemble_config.debug:
                                _ensemble_loss = float(fr_result.loss.item())
                                append_jsonl(
                                    subject_dir / "debug" / "fr_diagnostics.jsonl",
                                    {
                                        "step": step,
                                        "angles": [list(angle) for angle in angles],
                                        "ensemble_loss": _ensemble_loss,
                                        "weights": fr_result.diagnostics.weights,
                                        "per_surrogate_losses": fr_result.diagnostics.per_surrogate_losses,
                                        "raw_norms": fr_result.diagnostics.raw_norms,
                                        "normalized_norms": fr_result.diagnostics.normalized_norms,
                                        "pairwise_cosines": fr_result.diagnostics.pairwise_cosines,
                                        "pairwise_cosines_by_block": fr_result.diagnostics.pairwise_cosines_by_block,
                                        "low_norm_warnings": fr_result.diagnostics.low_norm_warnings,
                                    },
                                )
                                _print_fr_diagnostics(step, _ensemble_loss, fr_result.diagnostics)

                    # 3) Auxiliary losses use standard backward and accumulate into existing grads.
                    aux_loss = torch.tensor(0.0, device=self.device)
                    # Style-drive (CLIP) and content (VGG) are accumulated separately and injected via _apply_style_gradient.
                    style_drive_loss = torch.tensor(0.0, device=self.device)
                    # Separate dir/patch accumulators let the monitor split the style pull by channel; the combined loss is used otherwise.
                    style_dir_loss = torch.tensor(0.0, device=self.device)
                    style_patch_loss = torch.tensor(0.0, device=self.device)
                    content_loss = torch.tensor(0.0, device=self.device)
                    style_raw_norms: dict[str, float] = {}
                    tv_raw_norm: "float | None" = None
                    monitoring = self.monitor_every > 0 and (step % self.monitor_every == 0)
                    # Clean CLIP style scores: mean alignment toward the prompt (1 - loss term), independent of lambdas.
                    _dir_align_sum = 0.0
                    _patch_align_sum = 0.0
                    _n_style_views = 0
                    n_valid_views = 0

                    per_model_similarities = {runtime.model_key: [] for runtime in self.fr_runtimes}

                    # Pre-compute FR embeddings for all views per surrogate in one batch (non-color path).
                    batch_fr_embs: dict[str, list[torch.Tensor | None]] = {}
                    if not self.optimize_color:
                        aug_views = [
                            self._apply_input_diversity(render_cache[a]) if self.input_diversity else render_cache[a]
                            for a in angles
                        ]
                        # aug_views is shared across surrogates; with input_diversity, detections are recomputed on it.
                        if self.input_diversity:
                            aug_detections: list[FaceDetection | None] = [
                                detect_face_for_embed(img, self._shared_detector) for img in aug_views
                            ]
                        else:
                            assert view_detections is not None
                            aug_detections = [view_detections[a] for a in angles]
                        for runtime in self.fr_runtimes:
                            batch_fr_embs[runtime.model_key] = cast(FaceEmbedder, runtime.model).embed_batch(
                                aug_views, detections=aug_detections
                            )

                    # Patch-loss inputs per view (full frame, anchor, crop origins), encoded in one batched CLIP call after the loop.
                    clip_inputs: list[
                        tuple[torch.Tensor, torch.Tensor, "torch.Tensor | None"]
                    ] = []

                    for i, angle in enumerate(angles):
                        rgb_hwc = render_cache[angle]
                        rgb_chw = rgb_hwc.permute(2, 0, 1)  # (H,W,C) → (C,H,W)
                        # Avatar-region crop for VGG and CLIP-dir; the patch loss keeps the full frame.
                        _anch = step_anchors[angle] if step_anchors is not None else None
                        _bbox = _anch["bbox"] if _anch is not None else self.content_bbox.get(angle)
                        rgb_chw_content = _crop_chw(rgb_chw, _bbox)

                        # FR loss for the non-color path.
                        if not self.optimize_color:
                            per_view_losses: list[torch.Tensor] = []
                            for runtime in self.fr_runtimes:
                                emb = batch_fr_embs[runtime.model_key][i]
                                if emb is None:
                                    raise FaceNotDetectedError(
                                        "No face detected in rendered view."
                                    )
                                if self.impersonation_mode:
                                    target_emb = self.fr_target_embeddings[runtime.model_key]
                                    per_view_losses.append(
                                        1.0 - torch.cosine_similarity(emb, target_emb.expand_as(emb), dim=1).mean()
                                    )
                                else:
                                    ref_emb_rt = self.fr_reference_embeddings[runtime.model_key]
                                    sim = torch.cosine_similarity(emb, ref_emb_rt.expand_as(emb), dim=1).mean()
                                    per_view_losses.append(sim)
                                    per_model_similarities[runtime.model_key].append(sim.detach().item())
                            fr_loss = torch.stack(per_view_losses).mean()
                            aux_loss = aux_loss + self.lambda_fr * fr_loss

                        # Style-drive and content accumulate here and are injected as joint-normalized gradients (see _apply_style_gradient).
                        if self.clip_loss is not None:
                            # Directional term: content-crop vs content-crop.
                            per_view_anchor = (
                                _anch["clip"] if _anch is not None
                                else self.clip_anchor_features.get(angle, source_clip_features)
                            )
                            # Patch term: crops of the full frame vs the full-frame reference (fallback: source_clip_features).
                            per_view_anchor_full = (
                                _anch["clip_full"] if _anch is not None
                                else self.clip_anchor_features_full.get(angle, source_clip_features)
                            )
                            if per_view_anchor is not None:
                                # Not batched across views: TF32 makes the ViT output depend on batch shape at a level
                                # comparable to the directional signal.
                                _dir_term = self.clip_loss.direction_loss(rgb_chw_content, per_view_anchor)
                                # Constrained patch cropping uses this pose's accessory-overlapping crop origins. Fail
                                # loudly on a missing entry rather than silently falling back to uniform full-frame crops.
                                # Empty clip_crop_positions (image-anchor or no-anchor mode) means uniform cropping.
                                _crop_pos = (
                                    _anch["crop"] if _anch is not None
                                    else self.clip_crop_positions.get(angle)
                                )
                                if _anch is not None:
                                    if _crop_pos is None:
                                        raise RuntimeError(
                                            f"Invariant violated: pose {angle} reached the patch "
                                            f"loss with no crop origins — degenerate poses should "
                                            f"have been redrawn at sampling time."
                                        )
                                elif self.clip_crop_positions and angle not in self.clip_crop_positions:
                                    raise RuntimeError(
                                        f"Constrained patch cropping expected an anchor pose but got "
                                        f"non-anchor angle {angle}; this would silently fall back to "
                                        f"uniform (diluted) crops. Feed only self.anchor_poses here, "
                                        f"or precompute clip_crop_positions for this angle."
                                    )
                                # Both CLIP terms are deferred and batched across views after this loop.
                                clip_inputs.append(
                                    (rgb_chw, per_view_anchor_full, _crop_pos)
                                )
                                style_drive_loss = style_drive_loss + self.lambda_clip_dir * _dir_term
                                style_dir_loss = style_dir_loss + _dir_term
                                # Clean style-score = alignment toward the prompt (1 - loss).
                                _dir_align_sum += float(1.0 - _dir_term.detach().item())
                                _n_style_views += 1

                        if self.vgg is not None and (_anch is not None or self.vgg_anchor_features):
                            if _anch is not None:
                                # Built this step at this exact pose and already on the device.
                                anchor_vgg = _anch["vgg"]
                            else:
                                anchor_vgg = self.vgg_anchor_features.get(angle)
                                if anchor_vgg is not None:
                                    # Move this pose's host-resident VGG anchor to the GPU.
                                    anchor_vgg = {
                                        k: v.to(self.device, non_blocking=True)
                                        for k, v in anchor_vgg.items()
                                    }
                            if anchor_vgg is not None:
                                render_vgg = self.vgg(rgb_chw_content)
                                from .vgg import vgg_content_loss
                                _vgg_term = vgg_content_loss(render_vgg, anchor_vgg)
                                content_loss = content_loss + _vgg_term


                        n_valid_views += 1

                    # Batched CLIP patch encode over all views' crops; accumulators are sums, so order does not matter.
                    if self.clip_loss is not None and clip_inputs:
                        _patch_terms = self.clip_loss.patch_loss_multi(
                            [chw for chw, _, _ in clip_inputs],
                            [anc for _, anc, _ in clip_inputs],
                            [pos for _, _, pos in clip_inputs],
                        )
                        for _patch_term in _patch_terms:
                            style_drive_loss = style_drive_loss + self.lambda_clip_patch * _patch_term
                            style_patch_loss = style_patch_loss + _patch_term
                            _patch_align_sum += float(1.0 - _patch_term.detach().item())

                    # Inject style-drive and VGG gradients; must run before total_aux.backward() frees the
                    # render graph. Returns raw joint norms for monitoring.
                    _sd = (
                        style_drive_loss / n_valid_views
                        if (n_valid_views > 0 and style_drive_loss.requires_grad)
                        else None
                    )
                    _cl = (
                        content_loss / n_valid_views
                        if (n_valid_views > 0 and content_loss.requires_grad)
                        else None
                    )
                    _sdir = (
                        style_dir_loss / n_valid_views
                        if (n_valid_views > 0 and style_dir_loss.requires_grad)
                        else None
                    )
                    _spatch = (
                        style_patch_loss / n_valid_views
                        if (n_valid_views > 0 and style_patch_loss.requires_grad)
                        else None
                    )
                    if _sd is not None or _cl is not None:
                        # free_graph=True iff nothing after this needs the render graph (color path); the geometry
                        # path keeps it for total_aux.backward(). want_split (monitor steps) forces retain.
                        style_raw_norms = self._apply_style_gradient(
                            _sd,
                            _cl,
                            free_graph=not aux_loss.requires_grad,
                            style_dir_loss=_sdir,
                            style_patch_loss=_spatch,
                            want_split=monitoring and _sd is not None,
                            step=step,
                        )

                    # Per-view rendering losses averaged over views and back-propagated.
                    total_aux = (aux_loss / n_valid_views) if n_valid_views > 0 else aux_loss
                    if total_aux.requires_grad:
                        total_aux.backward()

                    # Graph TV is injected via its own joint-normalized gradient (see _apply_tv_gradient), not through aux_loss.
                    if self.lambda_tv > 0 and self._tv_edges is not None:
                        tv_raw_norm = self._apply_tv_gradient(step)

                    # Scale barrier: median-referenced restoring force on inflating splats, accumulated into acc_scaling.grad.
                    if self.scale_barrier_weight > 0:
                        barrier_loss = self._scale_barrier_loss()
                        if barrier_loss.requires_grad:
                            barrier_loss.backward()

                    # Separate learning rate for AC coefficients: rescaling the applied Adam step is exactly an
                    # element-wise learning rate, since Adam's moments do not depend on lr.
                    _ac = self._ac_slice()
                    _pre_ac = (
                        self.acc_features.data[_ac].clone()
                        if (optimizer is not None and _ac is not None and self.acc_features is not None)
                        else None
                    )
                    if optimizer is not None:
                        optimizer.step()
                    if _pre_ac is not None and self.acc_features is not None:
                        with torch.no_grad():
                            _post = self.acc_features.data[_ac]
                            self.acc_features.data[_ac] = _pre_ac + (_post - _pre_ac) * self._ac_lr_factor

                    if self.epsilon_color is not None and self.acc_features is not None and self.acc_features_init is not None:
                        with torch.no_grad():
                            delta = self.acc_features.data - self.acc_features_init
                            self.acc_features.data = self.acc_features_init + torch.clamp(
                                delta, -self.epsilon_color, self.epsilon_color
                            )

                    # Post-step deformation projection: low-pass the deformation p - p_init over the accessory
                    # kNN graph so neighboring Gaussians deform coherently.
                    if self.deform_smooth_steps > 0 and self._fr_graph_L is not None:
                        with torch.no_grad():
                            # Position + log-scale live in vector spaces: smooth the deformation directly.
                            for _p, _p0 in (
                                (self.acc_xyz, self.acc_xyz_init),
                                (self.acc_scaling, self.acc_scaling_init),
                            ):
                                if _p is not None and _p0 is not None:
                                    _p.data = _p0 + smooth_grad_over_graph(
                                        _p.data - _p0, self._fr_graph_L,
                                        self.deform_smooth_alpha, self.deform_smooth_steps, renorm=False,
                                    )
                            # Rotation (quaternion): smooth the quaternion deformation so neighbors
                            # keep their relative orientation (no fanning), then renormalize to unit.
                            if self.acc_rotation is not None and self.acc_rotation_init is not None:
                                _q = self.acc_rotation_init + smooth_grad_over_graph(
                                    self.acc_rotation.data - self.acc_rotation_init, self._fr_graph_L,
                                    self.deform_smooth_alpha, self.deform_smooth_steps, renorm=False,
                                )
                                self.acc_rotation.data = _q / _q.norm(dim=1, keepdim=True).clamp_min(1e-8)

                    # Init-referenced scale cap: no splat exceeds `epsilon_scale` x its own init size on any axis
                    # (an additive clamp of log(eps) on the log-scale deformation). One-sided, applied last.
                    if (
                        self.epsilon_scale is not None
                        and self.acc_scaling is not None
                        and self.acc_scaling_init is not None
                    ):
                        with torch.no_grad():
                            self.acc_scaling.data = torch.minimum(
                                self.acc_scaling.data,
                                self.acc_scaling_init + math.log(self.epsilon_scale),
                            )

                    if any(per_model_similarities.values()):
                        step_sims = {}
                        for key, values in per_model_similarities.items():
                            if not values:
                                continue
                            sim_tensor = torch.tensor(values, device=self.device)
                            if self.angle_aggregation == "mean":
                                step_sims[key] = sim_tensor.mean().item()
                            elif self.angle_aggregation == "max":
                                step_sims[key] = sim_tensor.max().item()
                            elif self.angle_aggregation == "min":
                                step_sims[key] = sim_tensor.min().item()
                            elif self.angle_aggregation == "median":
                                step_sims[key] = sim_tensor.median().item()
                            else:
                                step_sims[key] = sim_tensor.mean().item()

                        if step_sims:
                            agg_sim = sum(step_sims.values()) / len(step_sims)

                    # Monitoring: raw (pre-normalization) joint gradient norms per term (FR per surrogate; TV, style, VGG joint).
                    if self.monitor_every > 0 and (step % self.monitor_every == 0):
                        _sd_val = (
                            float((style_drive_loss / n_valid_views).detach().item())
                            if (n_valid_views > 0 and style_drive_loss.requires_grad)
                            else None
                        )
                        _vgg_val = (
                            float((content_loss / n_valid_views).detach().item())
                            if (n_valid_views > 0 and content_loss.requires_grad)
                            else None
                        )
                        # Clean CLIP style scores: mean alignment toward the prompt, independent of lambdas.
                        _style_dir = (_dir_align_sum / _n_style_views) if _n_style_views > 0 else None
                        _style_patch = (_patch_align_sum / _n_style_views) if _n_style_views > 0 else None
                        # Per-block FR-vs-style/VGG interaction:
                        #   align  = cos(g_fr, g_x)
                        #   coloc  = Pearson r of per-Gaussian |g|
                        #   cancel = ||fr_c + x_c|| / (||fr_c|| + ||x_c||); 1 = no cancellation
                        #   attr   = cos(realized .grad, g_x)
                        # fr/style/vgg block grads share the _fr_driven_params order.
                        _align: dict[str, float | None] = {}
                        _coloc: dict[str, float | None] = {}
                        _cancel: dict[str, float | None] = {}
                        _attr_fr: dict[str, float | None] = {}
                        _attr_style: dict[str, float | None] = {}
                        _align_vgg_fr: dict[str, float | None] = {}
                        _align_vgg_style: dict[str, float | None] = {}
                        _style_grads = self._last_style_block_grads.get("style")
                        _vgg_grads = self._last_style_block_grads.get("vgg")
                        _labels = self._fr_driven_param_labels()
                        _realized = [p.grad for p in self._fr_driven_params()]
                        _fr_grads = None
                        if fr_result is not None:
                            _fr_grads = (
                                (fr_result.gradient,)
                                if torch.is_tensor(fr_result.gradient)
                                else tuple(fr_result.gradient)
                            )
                        _style_jn = style_raw_norms.get("style")

                        def _cos(a: "torch.Tensor | None", b: "torch.Tensor | None") -> "float | None":
                            if a is None or b is None:
                                return None
                            af, bf = a.reshape(-1), b.reshape(-1)
                            if torch.linalg.vector_norm(af) < 1e-12 or torch.linalg.vector_norm(bf) < 1e-12:
                                return None
                            return float(torch.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=1).item())

                        for _i, _lbl in enumerate(_labels):
                            _gf = _fr_grads[_i] if (_fr_grads is not None and _i < len(_fr_grads)) else None
                            _gs = _style_grads[_i] if (_style_grads is not None and _i < len(_style_grads)) else None
                            _gv = _vgg_grads[_i] if (_vgg_grads is not None and _i < len(_vgg_grads)) else None
                            _gr = _realized[_i] if _i < len(_realized) else None
                            if _gf is not None and _gs is not None:
                                _a, _c = self._grad_interaction(_gf, _gs)
                                _align[_lbl], _coloc[_lbl] = _a, _c
                                # Cancellation on the actual λ-weighted injected contributions.
                                _fr_c = self.lambda_fr * _gf
                                _st_c = (
                                    (self.lambda_style / (_style_jn + 1e-8)) * _gs
                                    if (_style_jn is not None and self.lambda_style > 0)
                                    else torch.zeros_like(_gs)
                                )
                                _nfr = torch.linalg.vector_norm(_fr_c)
                                _nst = torch.linalg.vector_norm(_st_c)
                                _cancel[_lbl] = (
                                    float((torch.linalg.vector_norm(_fr_c + _st_c) / (_nfr + _nst)).item())
                                    if (_nfr + _nst) > 1e-12 else None
                                )
                            _attr_fr[_lbl] = _cos(_gr, _gf)
                            _attr_style[_lbl] = _cos(_gr, _gs)
                            _align_vgg_fr[_lbl] = _cos(_gv, _gf)
                            _align_vgg_style[_lbl] = _cos(_gv, _gs)
                        _crop_hit = (
                            self._accessory_crop_hit_rate() if self.clip_loss is not None else None
                        )
                        # Whether patch crops were constrained to accessory-overlapping windows this step (_crop_hit is the uniform baseline).
                        _crop_constrained = (
                            any(
                                (step_anchors[a]["crop"] if step_anchors is not None
                                 else self.clip_crop_positions.get(a)) is not None
                                for a in angles
                            )
                            if self.clip_loss is not None else None
                        )
                        _barrier_loss, _barrier_n_over, _barrier_max_anom = self._scale_barrier_stats()
                        append_jsonl(
                            subject_dir / "monitor.jsonl",
                            {
                                "step": step,
                                "per_surrogate_loss": step_sims,
                                "fr_raw_norms": (
                                    fr_result.diagnostics.raw_norms if fr_result is not None else {}
                                ),
                                "tv_raw_norm": tv_raw_norm,
                                "style_raw_norm": style_raw_norms.get("style"),
                                "vgg_raw_norm": style_raw_norms.get("vgg"),
                                # dir/patch split of the style pull (bare, lambda-free).
                                "style_dir_raw_norm": style_raw_norms.get("style_dir"),
                                "style_patch_raw_norm": style_raw_norms.get("style_patch"),
                                "style_drive_loss": _sd_val,
                                "vgg_loss": _vgg_val,
                                "style_score_dir": _style_dir,
                                "style_score_patch": _style_patch,
                                "align_fr_style": _align,
                                "coloc_fr_style": _coloc,
                                "cancel_fr_style": _cancel,
                                "attr_realized_fr": _attr_fr,
                                "attr_realized_style": _attr_style,
                                "align_vgg_fr": _align_vgg_fr,
                                "align_vgg_style": _align_vgg_style,
                                "patch_crop_hit_rate": _crop_hit,
                                "patch_crop_constrained": _crop_constrained,
                                # Scale-barrier activity.
                                "scale_barrier_loss": _barrier_loss,
                                "scale_barrier_n_over": _barrier_n_over,
                                "scale_barrier_max_anomaly": _barrier_max_anom,
                                # Pull-scaling factors.
                                "fr_pull_factor": self._fr_pull_factor,
                                "fr_pull_M": self._fr_pull_M,
                                "fr_pull_ema": self._fr_pull_ema,
                                "fr_pull_baseline": self._fr_pull_baseline,
                                "style_pull_factor": self._style_pull_factor,
                                "style_pull_M": self._style_pull_M,
                                "style_pull_baseline": self._style_pull_baseline,
                                "vgg_pull_factor": self._pull_state.get("vgg", {}).get("factor"),
                                "tv_pull_factor": self._pull_state.get("tv", {}).get("factor"),
                                "fr_gfr_norm": self._fr_gfr_norm,
                                "eff_ratio_fr_style": (
                                    self.lambda_fr * self._fr_pull_factor * self._fr_gfr_norm
                                    / (self.lambda_style + 1e-12)
                                    if self._fr_gfr_norm is not None else None
                                ),
                            },
                        )

                    # Free the per-step render graph (retained across this step's autograd.grad calls) before
                    # the next forward allocates; monitor reads above use detached values.
                    del render_cache, style_drive_loss, style_dir_loss, style_patch_loss
                    del content_loss, aux_loss, total_aux

                    break
                except FaceNotDetectedError as error:
                    if retry_idx >= MAX_FACE_RETRIES:
                        _abort_on_face_failure(step, error)
                    console.print(
                        f"[yellow]Step {step}: face detection failed "
                        f"(attempt {retry_idx + 1}/{MAX_FACE_RETRIES + 1}), "
                        f"resampling views...[/yellow]"
                    )
                    if optimizer is not None:
                        optimizer.zero_grad()
                    if self.acc_features is not None and self.acc_features.grad is not None:
                        self.acc_features.grad.zero_()
                    continue

            pbar.update(1)
            postfix = {k: f"{v:.3f}" for k, v in step_sims.items()} if step_sims else {"sim": f"{agg_sim:.4f}"}
            pbar.set_postfix(postfix)

            if self.preview_every > 0 and step % self.preview_every == 0 and step_sims:
                if self.show_preview:
                    with torch.no_grad():
                        frontal = self.render_with_modifications(orbit_cam=(0.0, 0.0, 0.0))
                    self._update_preview(step, frontal, step_sims)

            current_step = step + 1
            if self._should_save_checkpoint(current_step):
                self._save_checkpoint(run_output_dir, avatar_id, current_step, step_sims, agg_sim)

        pbar.close()

        with torch.no_grad():
            final_rgb = self.render_with_modifications()
            try:
                final_sims = self._compute_similarity_map(final_rgb)
            except FaceNotDetectedError as error:
                _abort_on_face_failure("final", error)
            final_sim = torch.stack(list(final_sims.values())).mean().item()
        delta = final_sim - baseline_sim
        delta_color = "green" if delta < 0 else "red"
        console.print(
            f"Final source similarity: [bold]{final_sim:.4f}[/bold]  "
            f"[dim]delta:[/dim] [{delta_color}]{delta:+.4f}[/{delta_color}]"
        )
        if self.impersonation_mode:
            with torch.no_grad():
                target_sims = {
                    runtime.model_key: torch.cosine_similarity(
                        cast(Callable[[torch.Tensor], torch.Tensor], runtime.model)(final_rgb),
                        self.fr_target_embeddings[runtime.model_key],
                        dim=1,
                    ).mean().item()
                    for runtime in self.fr_runtimes
                }
            target_sim_mean = sum(target_sims.values()) / len(target_sims)
            console.print(
                f"Final target similarity: [bold]{target_sim_mean:.4f}[/bold]  "
                f"[dim]({', '.join(f'{k}={v:.3f}' for k, v in target_sims.items())})[/dim]"
            )
        self.save_results()

    def save_results(self) -> None:
        """Save optimized PLY and renders."""
        avatar_id = self._avatar_output_id()
        output_name = self._run_output_dir()
        self._write_snapshot(output_name, avatar_id)
        console.print(f"[green]✓[/green] Saved  [bold]{output_name}[/bold]")
