"""Rank-K re-identification (Re@1 / Re@50).

The masked frontal is embedded with the held-out model and ranked by cosine
against a gallery of all subject prototypes plus CelebA distractors. ``k`` is the
0-indexed position of the subject's own prototype; Re@1 = mean(k == 0) and
Re@50 = mean(k < 50). Lower is stronger privacy.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .metrics import MetricInput, MetricResult, register

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kent.models.base import FaceEmbedder


def _load_hwc(path: Path) -> torch.Tensor:
    """Load a PNG as an HWC RGB float tensor in [0, 1]."""
    from kent.utils import load_image_from_file

    return load_image_from_file(str(path)).permute(1, 2, 0)


def rank_k(
    masked_image: torch.Tensor,
    subject: str,
    held_out_model: str,  # noqa: ARG001
    prototypes: dict[str, torch.Tensor],
    distractors: "torch.Tensor | None",
    embedder: "FaceEmbedder",
) -> dict[str, Any]:
    """Rank the subject's own prototype among the gallery for one masked frontal.

    ``prototypes`` maps subject to a (1, D) L2-normalized vector; ``distractors`` is
    an optional (N, D) matrix. Returns ``{rank, re_at_1, re_at_50, no_face}``; with
    no detectable face, ``no_face`` is True and ``rank`` is -1.
    """
    from .. import fr

    probe = fr.embed(embedder, masked_image)
    if probe is None:
        return {"rank": -1, "re_at_1": False, "re_at_50": False, "no_face": True}

    subject_ids = sorted(prototypes)
    device = probe.device
    proto_mat = torch.cat(
        [prototypes[sid].reshape(1, -1).float().to(device) for sid in subject_ids],
        dim=0,
    )
    true_row = subject_ids.index(subject)

    gallery = proto_mat
    if distractors is not None:
        gallery = torch.cat([proto_mat, distractors.float().to(device)], dim=0)

    sims = (gallery @ probe.reshape(-1, 1).float()).reshape(-1).detach().cpu().numpy()
    order = np.argsort(-sims)
    k = int(np.where(order == true_row)[0][0])

    return {"rank": k, "re_at_1": k == 0, "re_at_50": k < 50, "no_face": False}


def aggregate_rank_k(per_subject: dict[str, dict[str, float]]) -> dict[str, float]:
    """Fold summary from per-subject rows: Re@1, Re@50 and detection rate over detected faces."""
    detected = [f for f in per_subject.values() if f.get("no_face", 0.0) == 0.0]
    n = len(detected)
    ranks = np.asarray([f["rank"] for f in detected], dtype=np.int64)
    any_row = next(iter(per_subject.values()), {})
    return {
        "n_subjects": float(len(per_subject)),
        "n_detected": float(n),
        "n_no_face": float(len(per_subject) - n),
        "gallery_size": float(any_row.get("gallery_size", float("nan"))),
        "n_distractors": float(any_row.get("n_distractors", float("nan"))),
        "re_at_1": float((ranks == 0).mean()) if n else float("nan"),
        "re_at_50": float((ranks < 50).mean()) if n else float("nan"),
        "detection_rate": (n / len(per_subject)) if per_subject else float("nan"),
    }


@register("rank_k", "per_set", aggregate=aggregate_rank_k)
def metric_rank_k(inp: MetricInput) -> MetricResult:
    """Rank each subject's masked ``frontal.png`` against a gallery shared across the fold."""
    from ..layout import masked_path, subjects as all_subjects
    from .gallery_build import build_subject_prototypes, load_distractors

    result = MetricResult(metric="rank_k", method=inp.method, fold=inp.fold)

    # The gallery always contains every subject, not just the probed subset.
    prototypes = build_subject_prototypes(inp.fold, inp.embedder, all_subjects())
    distractors = load_distractors(inp.fold, inp.embedder, inp.device)
    n_distractors = 0 if distractors is None else int(distractors.shape[0])
    gallery_size = len(prototypes) + n_distractors

    n_missing = 0
    for subject in inp.subjects:
        frontal = masked_path(inp.method, inp.fold, subject, "frontal.png")
        if not frontal.exists():
            n_missing += 1
            continue

        scored = rank_k(
            _load_hwc(frontal),
            subject,
            inp.fold,
            prototypes,
            distractors,
            inp.embedder,
        )
        result.per_subject[subject] = {
            "rank": float(scored["rank"]),
            "re_at_1": float(bool(scored["re_at_1"])),
            "re_at_50": float(bool(scored["re_at_50"])),
            "no_face": float(bool(scored["no_face"])),
            "gallery_size": float(gallery_size),
            "n_distractors": float(n_distractors),
        }

    result.aggregate = {**aggregate_rank_k(result.per_subject), "n_missing": float(n_missing)}
    return result


__all__ = ["rank_k", "metric_rank_k", "aggregate_rank_k"]
