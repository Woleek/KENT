"""Metric registry.

A metric is a callable ``(MetricInput) -> MetricResult`` registered by name with
:func:`register` and a scope:

* ``per_image``: one masked frontal per subject vs a reference
* ``per_view``: the masked-view grid per subject
* ``per_set``: the whole collection at once (shared gallery, image distribution)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder

#: Iteration granularity a metric operates at.
Scope = Literal["per_image", "per_view", "per_set"]

_SCOPES: frozenset[str] = frozenset({"per_image", "per_view", "per_set"})


@dataclass(frozen=True)
class MetricInput:
    """Context for one ``(method, fold)``: the held-out FR ``embedder``, subject IDs and device."""

    method: str
    fold: str
    embedder: "FaceEmbedder"
    subjects: Sequence[str]
    device: torch.device


@dataclass
class MetricResult:
    """A metric's output over one ``(method, fold)``: per-subject rows and fold-level aggregate."""

    metric: str
    method: str
    fold: str
    per_subject: dict[str, dict[str, float]] = field(default_factory=dict)
    aggregate: dict[str, float] = field(default_factory=dict)


#: A registered metric callable.
MetricFn = Callable[[MetricInput], MetricResult]

#: Fold reducer: ``{subject: {field: value}} -> {field: value}``.
AggregateFn = Callable[[dict[str, dict[str, float]]], dict[str, float]]


@dataclass(frozen=True)
class MetricSpec:
    """A registered metric: name, scope, callable and optional fold reducer."""

    name: str
    scope: Scope
    fn: MetricFn
    aggregate: "AggregateFn | None" = None


_REGISTRY: dict[str, MetricSpec] = {}

#: Built-in metric modules, imported lazily by :func:`load_builtin_metrics`.
_BUILTIN_METRIC_MODULES: tuple[str, ...] = (
    "verify_1to1",
    "rank_k",
    "vrl",
    "quality.reference_quality",
    "quality.distributional",
    "quality.footprint",
)

_BUILTINS_LOADED: bool = False


def load_builtin_metrics() -> None:
    """Import the built-in metric modules so they register themselves (idempotent)."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    import importlib

    for module in _BUILTIN_METRIC_MODULES:
        importlib.import_module(f"{__package__}.{module}")
    _BUILTINS_LOADED = True


def register(
    name: str, scope: Scope, aggregate: "AggregateFn | None" = None
) -> Callable[[MetricFn], MetricFn]:
    """Decorator registering a metric under ``name``; raises on a duplicate name or unknown scope."""
    if scope not in _SCOPES:
        raise ValueError(
            f"Unknown metric scope '{scope}'. Expected one of {sorted(_SCOPES)}."
        )

    def _decorator(fn: MetricFn) -> MetricFn:
        if name in _REGISTRY:
            raise ValueError(f"Metric '{name}' is already registered.")
        _REGISTRY[name] = MetricSpec(name=name, scope=scope, fn=fn, aggregate=aggregate)
        return fn

    return _decorator


def get_metric(name: str) -> MetricSpec:
    """Return the :class:`MetricSpec` registered under ``name``."""
    load_builtin_metrics()
    try:
        return _REGISTRY[name]
    except KeyError as error:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"Unknown metric '{name}'. Registered metrics: {available}."
        ) from error


def list_metrics() -> list[str]:
    """Return the registered metric names, sorted."""
    load_builtin_metrics()
    return sorted(_REGISTRY)


def all_metrics() -> dict[str, MetricSpec]:
    """Return a copy of the full ``{name: MetricSpec}`` registry."""
    load_builtin_metrics()
    return dict(_REGISTRY)


__all__ = [
    "Scope",
    "MetricInput",
    "MetricResult",
    "MetricFn",
    "AggregateFn",
    "MetricSpec",
    "register",
    "get_metric",
    "list_metrics",
    "all_metrics",
    "load_builtin_metrics",
]
