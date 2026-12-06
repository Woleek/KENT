"""Evaluation harness: a registry of privacy and appearance metrics scored per method and held-out FR fold."""

from __future__ import annotations

from .metrics import (
    MetricFn,
    MetricInput,
    MetricResult,
    MetricSpec,
    Scope,
    all_metrics,
    get_metric,
    list_metrics,
    load_builtin_metrics,
    register,
)

__all__ = [
    "Scope",
    "MetricInput",
    "MetricResult",
    "MetricFn",
    "MetricSpec",
    "register",
    "get_metric",
    "list_metrics",
    "all_metrics",
    "load_builtin_metrics",
]
