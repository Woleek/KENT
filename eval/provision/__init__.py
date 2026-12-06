"""Provisioning: shared, method-agnostic inputs at one render geometry.

* :mod:`~eval.provision.render`: frontal view and K x K VRL grid.
* :mod:`~eval.provision.gt`: 1:1 reference photo and gallery prototype.
* :mod:`~eval.provision.align`: face detection and square face crops.
"""

from __future__ import annotations

from . import align, gt, render

__all__ = ["render", "gt", "align"]
