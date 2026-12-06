"""KENT as a harness method: ingests the masked PLYs produced by ``runs/run_masking.py``.

Re-renders each masked avatar at the harness frontal geometry and over the shared VRL grid, so KENT is
scored like any other registered method. The fold name is the held-out surrogate; KENT's output directory is tagged by
the trained surrogates. Set ``KENT_ROOT`` to score a different run.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from kent import config

from ...layout import LOOFold, masked_path
from ...run import ProducedArtifacts, register_method

#: Run directory holding the per-fold ``<embedder_tag>/`` subdirectories.
KENT_ROOT: Path = Path(
    os.environ.get(
        "KENT_ROOT",
        str(config.DATASETS_DIR / "seed42" / "AvatarsMasked" / "glasses" / "Fire"),
    )
)


def _masked_avatar_dir(fold: LOOFold, subject: str) -> Path:
    """Masked avatar directory for one subject and fold."""
    tag = "__".join(fold.train)
    return KENT_ROOT / tag / "avatars" / subject


class KENTMethod:
    """Renders already-produced KENT masked PLYs; performs no attack."""

    name: str = "kent"
    env: str = "core"
    vrl_capable: bool = True

    def produce(self, subject: str, fold: LOOFold) -> ProducedArtifacts:
        return self.produce_batch([subject], fold)[0]

    def produce_batch(
        self, subjects: Sequence[str], fold: LOOFold
    ) -> "list[ProducedArtifacts | None]":
        """Render each subject's masked PLY; subjects without one yield ``None``."""
        from ...provision.render import render_frontal, render_grid
        from ...run import save_hwc_png

        results: list[ProducedArtifacts | None] = []
        for subject in subjects:
            avatar_dir = _masked_avatar_dir(fold, subject)
            ply = avatar_dir / "point_cloud.ply"
            if not ply.exists():
                print(f"[kent] no masked PLY for subject {subject} fold "
                      f"{fold.name} at {ply} -> skipped.", flush=True)
                results.append(None)
                continue
            render = render_frontal(avatar_dir)  # HWC [0,1]
            dest = masked_path(self.name, fold.name, subject, "frontal.png", create_parents=True)
            save_hwc_png(render, dest)

            # VRL grid: render directly at the shared pose lattice.
            grid_dir = masked_path(self.name, fold.name, subject, "vrl_grid", create_parents=True)
            grid_dir.mkdir(parents=True, exist_ok=True)
            grid_views = render_grid(avatar_dir)  # (ox, oy, image) per view
            view_paths: list[Path] = []
            for i, (_ox, _oy, img) in enumerate(grid_views):
                vp = grid_dir / f"view_{i:03d}.png"
                save_hwc_png(img, vp)
                view_paths.append(vp)
            print(f"[kent] {subject} fold {fold.name}: frontal + {len(view_paths)}-view "
                  f"VRL grid -> {grid_dir}", flush=True)

            results.append(ProducedArtifacts(frontal=dest, views=tuple(view_paths), ply=ply))
        return results


register_method(KENTMethod())
