"""Path and name construction utilities for the avatar preparation pipeline."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path


def seqtag_from_sequences(sequences: list[str]) -> str:
    """Compute the VHAP sequence tag from a list of sequence names.

    E.g. ["EMO-1","EMO-2","EXP-3"] -> "EMO12EXP3"
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for seq in sequences:
        m = re.match(r"^([A-Z]+)-(\d+)", seq)
        if not m:
            raise ValueError(f"Cannot parse sequence name: {seq!r}")
        groups[m.group(1)].append(m.group(2))
    parts = []
    # Alphabetical order matches VHAP's convention (EMO before EXP).
    for prefix in sorted(groups.keys()):
        ordered_suffixes = [str(suffix) for suffix in sorted(groups[prefix], key=int)]
        parts.append(prefix + "".join(ordered_suffixes))
    return "".join(parts)


def vhap_output_dir(vhap_dir: Path, subject_id: str, seq: str) -> Path:
    """VHAP per-sequence tracking output directory."""
    return vhap_dir / "output" / "nersemble" / f"{subject_id}_{seq}_v16_DS4_wBg_staticOffset"


def vhap_export_dir(vhap_dir: Path, subject_id: str, seq: str) -> Path:
    """VHAP per-sequence NeRF-format export directory."""
    return (
        vhap_dir
        / "export"
        / "nersemble"
        / f"{subject_id}_{seq}_v16_DS4_whiteBg_staticOffset_maskBelowLine"
    )


def union_dataset_dir(vhap_dir: Path, subject_id: str, seqtag: str) -> Path:
    """VHAP combined union dataset directory."""
    name = f"UNION10_{subject_id}_{seqtag}_v16_DS4_whiteBg_staticOffset_maskBelowLine"
    return vhap_dir / "export" / "nersemble" / name


def find_latest_checkpoint(train_output_dir: Path) -> Path:
    """Return the path to the highest-iteration checkpoint directory.

    Returns the `iteration_N/` directory (parent of point_cloud.ply).
    """
    checkpoints = sorted(
        (train_output_dir / "point_cloud").glob("iteration_*/point_cloud.ply"),
        key=lambda p: int(p.parent.name.split("_")[1]),
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found under {train_output_dir / 'point_cloud'}"
        )
    return checkpoints[-1].parent
