"""Canonical paths, the FR surrogate pool, and the LOO protocol.

Dataset roots come from ``kent.config``; results go under ``eval/results``.

Inputs::

    datasets/Avatars/
        avatars/<subject>/{point_cloud.ply, flame_param.npz}
        images/<subject>/<gt>.png
        renders/<subject>.png
    datasets/AvatarsAccesorized/glasses/
        avatars/<subject>/point_cloud.ply
        renders/<subject>.png

Outputs::

    eval/results/
        masked/<method>/<fold>/<subject>/{frontal.png, view_<i>.png, point_cloud.ply}
        clean/<subject>/{frontal.png, view_<i>.png}
        tables/<metric>.tsv

``<fold>`` is the held-out surrogate under leave-one-out.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from kent import config

#: FR surrogates used for LOO evaluation and for injection into optimizer-based methods.
SURROGATES: tuple[str, ...] = ("ir152", "irse50", "mobileface", "facenet")


@dataclass(frozen=True)
class LOOFold:
    """One leave-one-out fold: evaluate on ``held_out``, optimize against ``train``."""

    held_out: str
    train: tuple[str, ...]

    @property
    def name(self) -> str:
        """Fold key used in output paths."""
        return self.held_out


def loo_folds(surrogates: tuple[str, ...] = SURROGATES) -> Iterator[LOOFold]:
    """Yield one fold per surrogate."""
    for held_out in surrogates:
        train = tuple(name for name in surrogates if name != held_out)
        yield LOOFold(held_out=held_out, train=train)


#: Accessory used for accessorized avatars.
ACCESSORY_NAME: str = "glasses"

#: Bare-head avatars.
AVATARS_ROOT: Path = config.DATASETS_DIR / "Avatars"
BARE_AVATARS_DIR: Path = AVATARS_ROOT / "avatars"
BARE_RENDERS_DIR: Path = AVATARS_ROOT / "renders"
GT_IMAGES_DIR: Path = config.AVATARS_GT_DIR  # datasets/Avatars/images

#: Accessory-bearing avatars.
ACCESSORIZED_ROOT: Path = config.AVATARS_ACCESSORIZED_DIR / ACCESSORY_NAME
ACCESSORIZED_AVATARS_DIR: Path = ACCESSORIZED_ROOT / "avatars"
ACCESSORIZED_RENDERS_DIR: Path = ACCESSORIZED_ROOT / "renders"

EVAL_DIR: Path = Path(__file__).resolve().parent
#: Results root; override with ``EVAL_RESULTS_DIR``.
RESULTS_DIR: Path = Path(os.environ.get("EVAL_RESULTS_DIR", str(EVAL_DIR / "results")))
MASKED_DIR: Path = RESULTS_DIR / "masked"
CLEAN_DIR: Path = RESULTS_DIR / "clean"
TABLES_DIR: Path = RESULTS_DIR / "tables"


def subjects(require_ply: bool = True) -> list[str]:
    """Sorted subject IDs under the bare avatars directory (optionally requiring a ``point_cloud.ply``)."""
    if not BARE_AVATARS_DIR.is_dir():
        return []
    ids: list[str] = []
    for entry in sorted(BARE_AVATARS_DIR.iterdir()):
        if not entry.is_dir():
            continue
        if require_ply and not (entry / "point_cloud.ply").exists():
            continue
        ids.append(entry.name)
    return ids


def bare_avatar_dir(subject: str) -> Path:
    """Directory holding the bare-head ``point_cloud.ply`` + ``flame_param.npz``."""
    return BARE_AVATARS_DIR / subject


def bare_render(subject: str) -> Path:
    """Bare frontal render for ``subject``."""
    return BARE_RENDERS_DIR / f"{subject}.png"


def accessorized_avatar_dir(subject: str) -> Path:
    """Directory with the accessory-bearing ``point_cloud.ply``."""
    return ACCESSORIZED_AVATARS_DIR / subject


def accessorized_render(subject: str) -> Path:
    """Accessorized frontal preview for ``subject``."""
    return ACCESSORIZED_RENDERS_DIR / f"{subject}.png"


def gt_dir(subject: str) -> Path:
    """Directory of GT identity photos for ``subject``."""
    return GT_IMAGES_DIR / subject


def _resolve(path: Path, create_parents: bool) -> Path:
    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def masked_path(
    method: str,
    fold: str,
    subject: str,
    name: str,
    create_parents: bool = False,
) -> Path:
    """Path ``results/masked/<method>/<fold>/<subject>/<name>``."""
    path = MASKED_DIR / method / fold / subject / name
    return _resolve(path, create_parents)


def clean_path(subject: str, name: str, create_parents: bool = False) -> Path:
    """Path to a clean-reference artifact ``results/clean/<subject>/<name>``."""
    path = CLEAN_DIR / subject / name
    return _resolve(path, create_parents)


def table_path(metric: str, create_parents: bool = False) -> Path:
    """Path to a metric table ``results/tables/<metric>.tsv``."""
    path = TABLES_DIR / f"{metric}.tsv"
    return _resolve(path, create_parents)


__all__ = [
    "SURROGATES",
    "LOOFold",
    "loo_folds",
    "ACCESSORY_NAME",
    "AVATARS_ROOT",
    "BARE_AVATARS_DIR",
    "BARE_RENDERS_DIR",
    "GT_IMAGES_DIR",
    "ACCESSORIZED_ROOT",
    "ACCESSORIZED_AVATARS_DIR",
    "ACCESSORIZED_RENDERS_DIR",
    "EVAL_DIR",
    "RESULTS_DIR",
    "MASKED_DIR",
    "CLEAN_DIR",
    "TABLES_DIR",
    "subjects",
    "bare_avatar_dir",
    "bare_render",
    "accessorized_avatar_dir",
    "accessorized_render",
    "gt_dir",
    "masked_path",
    "clean_path",
    "table_path",
]
