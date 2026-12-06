"""Adversarial attack pipeline for KENT framework."""

from .clip_masker import KENT
from .fr_ensemble import (
    FREnsembleConfig,
    FREnsembleDiagnostics,
    FREnsembleState,
    FREnsembleStepResult,
    SurrogateRuntime,
    build_surrogate_runtimes,
    compute_ensemble_gradient,
    parse_model_key,
    precompute_reference_embeddings,
    validate_surrogate_keys,
)
from .io import (
    ensure_clip_output_structure,
    ensure_output_structure,
    normalize_camera_angles,
)

__all__ = [
    "KENT",
    "normalize_camera_angles",
    "ensure_output_structure",
    "ensure_clip_output_structure",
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
