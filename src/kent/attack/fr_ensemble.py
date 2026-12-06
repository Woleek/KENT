"""Face recognition surrogate ensemble utilities for KENT training-time gradients."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import cast

import torch

from ..models import get_model_spec, get_verification_model


@dataclass(frozen=True)
class FREnsembleConfig:
    """Configuration for FR surrogate ensemble construction and gradient coordination."""

    surrogate_keys: tuple[str, ...] = (
        "arcface:r50",
        "facenet:vggface2",
    )
    normalization_epsilon: float = 1e-8
    low_norm_threshold: float = 1e-12
    loss_weight_ema: float = 0.9
    debug: bool = False
    weight_floor: float = 0.01
    """Lower bound on each surrogate's EMA before weight normalization (raw-cosine mode)."""
    weight_by_margin: bool = False
    """Weight surrogates by EMA of (loss - threshold) instead of raw loss."""

    def __post_init__(self) -> None:
        if self.weight_floor < 0.0:
            raise ValueError("weight_floor must be >= 0.0.")
        if not (0.0 <= self.loss_weight_ema < 1.0):
            raise ValueError("loss_weight_ema must be in [0.0, 1.0). Use 0.0 to disable.")


@dataclass
class FREnsembleState:
    """Mutable per-run EMA loss state for loss-proportional gradient weighting."""

    ema_losses: dict[str, float] = field(default_factory=dict)


def parse_model_key(model_key: str) -> tuple[str, str | None]:
    """Parse a surrogate model key in the form model or model:variant."""

    normalized = model_key.strip()
    if not normalized:
        raise ValueError("Surrogate model key cannot be empty.")
    if ":" not in normalized:
        return normalized, None

    model_name, variant = normalized.split(":", 1)
    model_name = model_name.strip()
    variant = variant.strip()
    if not model_name:
        raise ValueError(f"Invalid surrogate key '{model_key}': missing model name.")
    if not variant:
        raise ValueError(f"Invalid surrogate key '{model_key}': missing variant.")
    return model_name, variant


def validate_surrogate_keys(config: FREnsembleConfig) -> None:
    """Validate surrogate count policy and key format."""

    count = len(config.surrogate_keys)
    if count < 1:
        raise ValueError("At least 1 model key is required.")

    for key in config.surrogate_keys:
        parse_model_key(key)


@dataclass(frozen=True)
class SurrogateRuntime:
    """Resolved runtime state for one FR surrogate model."""

    model_key: str
    model_name: str
    variant: str | None
    model: object
    spec: object
    checkpoint_path: str
    preprocess_hash: str


def _joint_normalize(grads: tuple[torch.Tensor, ...], eps: float) -> tuple[torch.Tensor, ...]:
    """Scale all blocks by one shared factor so the concatenated gradient has unit norm."""
    jn = torch.sqrt(sum(torch.linalg.vector_norm(g) ** 2 for g in grads))
    return tuple(g / (jn + eps) for g in grads)


def _resolve_checkpoint_path(spec: object) -> str:
    assets = getattr(spec, "assets", ())
    for asset in assets:
        if getattr(asset, "key", "") != "checkpoint":
            continue

        candidates: list[Path] = []
        primary = getattr(asset, "path", None)
        if primary is not None:
            candidates.append(Path(str(primary)).expanduser())

        for alt in getattr(asset, "alt_paths", ()):  # pragma: no branch
            candidates.append(Path(str(alt)).expanduser())

        if not candidates:
            break

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve(strict=False).as_posix()

        return candidates[0].resolve(strict=False).as_posix()

    return "<unknown>"


def _build_preprocess_hash(spec: object, checkpoint_path: str) -> str:
    parts = [
        str(getattr(spec, "model_id", "")),
        str(getattr(spec, "normalization", "")),
        str(getattr(spec, "detector", "")),
        str(getattr(spec, "alignment", "")),
        str(getattr(spec, "input_size", "")),
        checkpoint_path,
    ]
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_surrogate_runtimes(
    config: FREnsembleConfig,
    device: torch.device,
) -> list[SurrogateRuntime]:
    """Build runtime model handles and deterministic metadata for each surrogate."""

    validate_surrogate_keys(config)

    runtimes: list[SurrogateRuntime] = []
    for key in config.surrogate_keys:
        model_name, variant = parse_model_key(key)
        spec = get_model_spec(model_name, variant)
        model = get_verification_model(model_name, device=device, variant=variant)
        checkpoint_path = _resolve_checkpoint_path(spec)
        runtimes.append(
            SurrogateRuntime(
                model_key=key,
                model_name=model_name,
                variant=variant,
                model=model,
                spec=spec,
                checkpoint_path=checkpoint_path,
                preprocess_hash=_build_preprocess_hash(spec, checkpoint_path),
            )
        )

    return runtimes


def precompute_reference_embeddings(
    runtimes: Sequence[SurrogateRuntime],
    source_image_hwc: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Precompute detached source embeddings for each surrogate model."""

    refs: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for runtime in runtimes:
            model = runtime.model
            if not callable(model):
                raise TypeError(f"Model for key '{runtime.model_key}' is not callable.")
            embedding = cast(torch.Tensor, model(source_image_hwc))
            refs[runtime.model_key] = embedding.detach().clone()
    return refs


@dataclass(frozen=True)
class FREnsembleDiagnostics:
    """Per-step diagnostics emitted by the FR ensemble gradient coordinator."""

    per_surrogate_losses: dict[str, float]
    weights: dict[str, float]
    raw_norms: dict[str, float]
    normalized_norms: dict[str, float]
    pairwise_cosines: dict[str, float]
    # Per-block pairwise cosines: {block_label: {"a|b": cos}}.
    pairwise_cosines_by_block: dict[str, dict[str, float]]
    # Per-block gradient norms per surrogate, before joint normalization.
    raw_per_block_norms: dict[str, dict[str, float]]
    # {surrogate_key: [block_label, ...]} for blocks whose raw gradient is exactly zero
    # (suggests a graph-disconnected parameter).
    disconnected_blocks: dict[str, list[str]]
    low_norm_warnings: list[str]


@dataclass(frozen=True)
class FREnsembleStepResult:
    """Combined ensemble gradient and diagnostics for one optimization step."""

    loss: torch.Tensor
    gradient: "torch.Tensor | tuple[torch.Tensor, ...]"
    diagnostics: FREnsembleDiagnostics


def _pairwise_cosines(gradients: dict[str, torch.Tensor]) -> dict[str, float]:
    pairwise: dict[str, float] = {}
    for left, right in combinations(sorted(gradients), 2):
        g_left = gradients[left].reshape(-1)
        g_right = gradients[right].reshape(-1)
        cosine = torch.nn.functional.cosine_similarity(
            g_left.unsqueeze(0),
            g_right.unsqueeze(0),
            dim=1,
            eps=1e-12,
        ).item()
        pairwise[f"{left}|{right}"] = float(cosine)
    return pairwise


def _resolve_threshold(surrogate_key: str) -> float:
    model_name, variant = parse_model_key(surrogate_key)
    threshold = get_model_spec(model_name, variant).threshold
    if threshold is None:
        raise ValueError(
            f"weight_by_margin=True requires a calibrated threshold for '{surrogate_key}', "
            "but none is set in its model spec."
        )
    return threshold


def _compute_weights(
    config: FREnsembleConfig,
    surrogate_keys: Sequence[str],
    per_surrogate_losses: dict[str, float],
    state: FREnsembleState | None,
) -> dict[str, float]:
    n = len(surrogate_keys)
    if state is None or config.loss_weight_ema == 0.0:
        return {key: 1.0 / n for key in surrogate_keys}

    alpha = config.loss_weight_ema
    if config.weight_by_margin:
        values = {key: per_surrogate_losses[key] - _resolve_threshold(key) for key in surrogate_keys}
    else:
        values = per_surrogate_losses

    for key in surrogate_keys:
        if key not in state.ema_losses:
            state.ema_losses[key] = values[key]
        else:
            state.ema_losses[key] = alpha * state.ema_losses[key] + (1.0 - alpha) * values[key]

    # Floor the EMA so a negative cosine cannot give a negative weight.
    floor = 0.0 if config.weight_by_margin else config.weight_floor
    weight_raw = {key: max(state.ema_losses[key], floor) for key in surrogate_keys}

    total = sum(weight_raw[key] for key in surrogate_keys)
    if total <= 0.0:
        return {key: 1.0 / n for key in surrogate_keys}
    return {key: weight_raw[key] / total for key in surrogate_keys}


def _pairwise_cosines_by_block(
    per_param_grads: dict[str, tuple[torch.Tensor, ...]],
    labels: Sequence[str] | None,
) -> dict[str, dict[str, float]]:
    """Pairwise gradient cosine computed separately for each parameter block."""
    keys = sorted(per_param_grads)
    if not keys:
        return {}
    n_blocks = len(per_param_grads[keys[0]])
    block_labels = list(labels) if labels and len(labels) == n_blocks else [f"p{i}" for i in range(n_blocks)]
    out: dict[str, dict[str, float]] = {}
    for bi, blabel in enumerate(block_labels):
        pw: dict[str, float] = {}
        for left, right in combinations(keys, 2):
            gl = per_param_grads[left][bi].reshape(-1)
            gr = per_param_grads[right][bi].reshape(-1)
            pw[f"{left}|{right}"] = float(
                torch.nn.functional.cosine_similarity(gl.unsqueeze(0), gr.unsqueeze(0), dim=1, eps=1e-12).item()
            )
        out[blabel] = pw
    return out


def compute_ensemble_gradient(
    config: FREnsembleConfig,
    surrogate_keys: Sequence[str],
    trainable_param: "torch.Tensor | Sequence[torch.Tensor]",
    views: Sequence[tuple[float, float, float]],
    view_loss_fn: Callable[[str, Sequence[tuple[float, float, float]]], Sequence[torch.Tensor]],
    state: FREnsembleState | None = None,
    param_labels: Sequence[str] | None = None,
) -> FREnsembleStepResult:
    """Compute the weighted FR ensemble gradient across surrogates.

    view_loss_fn(surrogate_key, views) returns one loss tensor per view. Each surrogate's
    gradient of its mean view loss is joint-normalized, then combined with loss-based weights.
    trainable_param is a tensor (tensor gradient) or a sequence of tensors (tuple gradient).
    """

    if len(surrogate_keys) == 0:
        raise ValueError("No surrogate keys provided to compute_ensemble_gradient.")
    if len(views) == 0:
        raise ValueError("No views provided to compute_ensemble_gradient.")

    single_input = torch.is_tensor(trainable_param)
    params = (trainable_param,) if single_input else tuple(trainable_param)

    eps = config.normalization_epsilon
    per_surrogate_losses: dict[str, float] = {}
    raw_norms: dict[str, float] = {}
    normalized_norms: dict[str, float] = {}
    raw_gradients: dict[str, tuple[torch.Tensor, ...]] = {}
    normalized_gradients: dict[str, tuple[torch.Tensor, ...]] = {}
    raw_per_block_norms: dict[str, dict[str, float]] = {}
    disconnected_blocks: dict[str, list[str]] = {}
    low_norm_warnings: list[str] = []
    detached_mean_losses: list[torch.Tensor] = []

    def _grad(loss: torch.Tensor) -> tuple[torch.Tensor, ...]:
        gs = torch.autograd.grad(
            loss, params, retain_graph=True, create_graph=False, allow_unused=True
        )
        return tuple(g if g is not None else torch.zeros_like(p) for g, p in zip(gs, params))

    def _joint_norm(grads: tuple[torch.Tensor, ...]) -> float:
        return float(torch.sqrt(sum(torch.linalg.vector_norm(g) ** 2 for g in grads)).item())

    for surrogate_key in surrogate_keys:
        losses = list(view_loss_fn(surrogate_key, views))
        mean_loss = torch.stack(losses).mean()

        raw_grad = _grad(mean_loss)

        raw_norm = _joint_norm(raw_grad)
        if raw_norm < config.low_norm_threshold:
            low_norm_warnings.append(surrogate_key)

        raw_per_block_norms[surrogate_key] = {
            (param_labels[i] if param_labels and i < len(param_labels) else f"p{i}"): float(
                torch.linalg.vector_norm(raw_grad[i]).item()
            )
            for i in range(len(params))
        }
        surrogate_loss_value = float(mean_loss.detach().item())
        # Only flag zero blocks while the loss is nonzero.
        if surrogate_loss_value > 0.0:
            zero_blocks = [label for label, norm in raw_per_block_norms[surrogate_key].items() if norm == 0.0]
            if zero_blocks:
                disconnected_blocks[surrogate_key] = zero_blocks

        normalized = _joint_normalize(raw_grad, eps)

        per_surrogate_losses[surrogate_key] = surrogate_loss_value
        raw_norms[surrogate_key] = float(raw_norm)
        normalized_norms[surrogate_key] = _joint_norm(normalized)
        raw_gradients[surrogate_key] = tuple(g.detach() for g in raw_grad)
        normalized_gradients[surrogate_key] = tuple(g.detach() for g in normalized)
        detached_mean_losses.append(mean_loss.detach())

    weights = _compute_weights(config, surrogate_keys, per_surrogate_losses, state)

    ensemble_gradient = [
        torch.stack(
            [weights[key] * normalized_gradients[key][i] for key in surrogate_keys],
            dim=0,
        ).sum(dim=0)
        for i in range(len(params))
    ]

    raw_grad_concat = {
        key: torch.cat([g.reshape(-1) for g in raw_gradients[key]]) for key in surrogate_keys
    }
    diagnostics = FREnsembleDiagnostics(
        per_surrogate_losses=per_surrogate_losses,
        weights=weights,
        raw_norms=raw_norms,
        normalized_norms=normalized_norms,
        pairwise_cosines=_pairwise_cosines(raw_grad_concat),
        pairwise_cosines_by_block=_pairwise_cosines_by_block(normalized_gradients, param_labels),
        raw_per_block_norms=raw_per_block_norms,
        disconnected_blocks=disconnected_blocks,
        low_norm_warnings=low_norm_warnings,
    )
    return FREnsembleStepResult(
        loss=torch.stack(detached_mean_losses).mean(),
        gradient=ensemble_gradient[0] if single_input else tuple(ensemble_gradient),
        diagnostics=diagnostics,
    )


__all__ = [
    "FREnsembleConfig",
    "FREnsembleDiagnostics",
    "FREnsembleState",
    "FREnsembleStepResult",
    "SurrogateRuntime",
    "build_surrogate_runtimes",
    "compute_ensemble_gradient",
    "parse_model_key",
    "precompute_reference_embeddings",
    "validate_surrogate_keys",
]
