"""Viewpoint-Robust Leakage (VRL).

Each view of a pre-rendered viewpoint grid is embedded with the held-out model
and compared to the subject's prototype. Per-view similarities are pooled over
the fold's subjects. ``vrl_auc`` is the normalized area under the leakage curve
(fraction of views with similarity >= tau) over [tau*, 1]; ``op_leak_rate`` is
the fraction of views at or above tau*; ``wc_leak_rate`` is the same for each
subject's worst view. Lower is stronger privacy.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .metrics import MetricInput, MetricResult, register

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder


def leakage_curve(sims: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Fraction of similarities >= tau, for each tau."""
    return (sims[None, :] >= taus[:, None]).mean(axis=1)


def vrl_auc(sims: np.ndarray, tau_star: float, n: int = 1024) -> float:
    """Normalized area under the leakage curve over [tau*, 1]."""
    taus = np.linspace(tau_star, 1.0, n)
    L = leakage_curve(sims, taus)
    _trapz = getattr(np, "trapezoid", np.trapz)
    area = float(_trapz(L, taus))
    span = max(1.0 - tau_star, 1e-9)
    return area / span


def compute_model_metrics(
    per_subject_sims: dict[str, list[float]], tau_star: float
) -> dict:
    """Population VRL metrics over ``{subject: [per-view cosines]}``."""
    all_sims = np.array(
        [s for v in per_subject_sims.values() for s in v], dtype=np.float64
    )
    wc = np.array(
        [max(v) for v in per_subject_sims.values() if v], dtype=np.float64
    )
    if all_sims.size == 0:
        return {"n_views": 0, "n_subjects": 0}
    return {
        "tau_star": round(tau_star, 6),
        "n_views": int(all_sims.size),
        "n_subjects": int(wc.size),
        "mean_sim": round(float(all_sims.mean()), 6),
        "max_sim": round(float(all_sims.max()), 6),
        "vrl_auc": round(vrl_auc(all_sims, tau_star), 6),
        "op_leak_rate": round(float((all_sims >= tau_star).mean()), 6),
        "wc_sim_mean": round(float(wc.mean()), 6),
        "wc_sim_median": round(float(np.median(wc)), 6),
        "wc_sim_max": round(float(wc.max()), 6),
        "wc_leak_rate": round(float((wc >= tau_star).mean()), 6),
    }


def score_grid(
    grid_dir: Path,
    subject: str,
    held_out_model: str,
    prototypes: dict[str, torch.Tensor],
    embedder: "FaceEmbedder",
) -> dict[str, Any]:
    """Per-subject VRL from the grid PNGs in ``grid_dir``.

    Views with no detectable face are dropped. Returns the per-subject metrics plus
    ``sims``, ``per_view``, ``n_views`` and ``n_detected`` for pooling.
    """
    from .. import fr
    from kent.utils import load_image_from_file

    tau_star = fr.threshold(held_out_model)
    proto = prototypes[subject].reshape(1, -1).float().to(embedder.device)

    view_paths = sorted(grid_dir.glob("*.png"))
    kept: list[float] = []
    per_view: list[tuple[str, float]] = []  # (view stem, cosine; nan = no face)
    for path in view_paths:
        image = load_image_from_file(str(path)).permute(1, 2, 0)
        emb = fr.embed(embedder, image)
        if emb is not None:
            kept.append(fr.cosine(emb, proto))
        per_view.append((path.stem, kept[-1] if emb is not None else float("nan")))

    n_views = len(view_paths)
    n_detected = len(kept)
    detection_rate = (n_detected / n_views) if n_views else 0.0

    if not kept:
        return {
            "vrl_auc": float("nan"),
            "wc_sim_max": float("nan"),
            "wc_leak_rate": float("nan"),
            "op_leak_rate": float("nan"),
            "detection_rate": 0.0,
            "sims": [],
            "per_view": per_view,
            "n_views": n_views,
            "n_detected": 0,
        }

    m = compute_model_metrics({subject: kept}, tau_star)
    return {
        "vrl_auc": float(m["vrl_auc"]),
        "wc_sim_max": float(m["wc_sim_max"]),
        "wc_leak_rate": float(m["wc_leak_rate"]),
        "op_leak_rate": float(m["op_leak_rate"]),
        "detection_rate": detection_rate,
        "sims": kept,
        "per_view": per_view,
        "n_views": n_views,
        "n_detected": n_detected,
    }


@register("vrl", "per_view")
def metric_vrl(inp: MetricInput) -> MetricResult:
    """Score each subject's saved ``vrl_grid/`` and pool the per-view cosines over the fold.

    Subjects without a grid are counted in ``n_missing`` and skipped.
    """
    from .. import fr
    from ..layout import masked_path
    from .gallery_build import build_subject_prototypes

    result = MetricResult(metric="vrl", method=inp.method, fold=inp.fold)

    tau_star = fr.threshold(inp.fold)
    prototypes = build_subject_prototypes(inp.fold, inp.embedder, list(inp.subjects))

    per_subject_sims: dict[str, list[float]] = {}
    total_views = 0
    detected_views = 0
    n_missing = 0
    view_rows: list[str] = []

    for subject in inp.subjects:
        grid_dir = masked_path(inp.method, inp.fold, subject, "vrl_grid")
        if not grid_dir.is_dir() or not any(grid_dir.glob("*.png")):
            n_missing += 1
            continue

        scored = score_grid(grid_dir, subject, inp.fold, prototypes, inp.embedder)
        result.per_subject[subject] = {
            "vrl_auc": float(scored["vrl_auc"]),
            "wc_sim_max": float(scored["wc_sim_max"]),
            "wc_leak_rate": float(scored["wc_leak_rate"]),
            "op_leak_rate": float(scored["op_leak_rate"]),
            "detection_rate": float(scored["detection_rate"]),
        }
        view_rows.extend(f"{subject}\t{stem}\t{cos:.6f}" for stem, cos in scored["per_view"])
        total_views += int(scored["n_views"])
        detected_views += int(scored["n_detected"])
        if scored["sims"]:
            per_subject_sims[subject] = scored["sims"]

    aggregate: dict[str, float] = {
        "n_subjects": float(len(inp.subjects)),
        "n_subjects_scored": float(len(per_subject_sims)),
        "n_missing": float(n_missing),
        "detection_rate": (detected_views / total_views) if total_views else float("nan"),
    }
    if per_subject_sims:
        population = compute_model_metrics(per_subject_sims, tau_star)
        aggregate.update({key: float(value) for key, value in population.items()})
    result.aggregate = aggregate
    _write_per_view(inp.method, inp.fold, view_rows)
    return result


def _write_per_view(method: str, fold: str, rows: list[str]) -> None:
    """Write every view's cosine (nan if no face) to ``tables/vrl_views/<method>__<fold>.tsv``."""
    from ..layout import TABLES_DIR

    out = TABLES_DIR / "vrl_views" / f"{method}__{fold}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("subject\tview\tcos\n" + "".join(r + "\n" for r in rows))


__all__ = [
    "leakage_curve",
    "vrl_auc",
    "compute_model_metrics",
    "metric_vrl",
]
