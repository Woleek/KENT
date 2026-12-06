"""KENT: adversarial identity masking via accessory Gaussian perturbation."""

from .config import DATASETS_DIR, MODELS_DIR, ROOT_DIR

__all__ = [
    "KENT",
    "ROOT_DIR",
    "DATASETS_DIR",
    "MODELS_DIR",
]


def __getattr__(name: str):
    if name == "KENT":
        from .attack import KENT

        return KENT
    raise AttributeError(f"module 'kent' has no attribute {name!r}")
