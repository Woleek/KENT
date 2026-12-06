"""Appearance metrics, scored on the face crop of the masked image against the clean bare-avatar render.

``lpips``, ``ssim``, ``psnr``: full-reference perceptibility, per image.
``kid``: realism of the masked-face set vs real GT faces, per set.
``mod_area``: percent of the visible face that is changed.
"""

from __future__ import annotations

from . import distributional  # noqa: F401  (registers 'kid')
from . import footprint  # noqa: F401  (registers 'mod_area')
from . import reference_quality  # noqa: F401  (registers 'lpips'/'ssim'/'psnr')

__all__ = ["reference_quality", "distributional", "footprint"]
