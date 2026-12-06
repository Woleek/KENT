"""Configuration for KENT package."""

from pathlib import Path

# src/kent/config.py -> src/kent -> src -> repo root
ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
PACKAGE_DIR = ROOT_DIR / "src" / "kent"
DATASETS_DIR = ROOT_DIR / "datasets"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
GAUSSIAN_AVATARS_DIR = ROOT_DIR / "external" / "GaussianAvatars"
VHAP_DIR = ROOT_DIR / "external" / "VHAP"

# Ground-truth identity photo galleries, keyed by subject ID subdirectory.
AVATARS_GT_DIR = DATASETS_DIR / "Avatars" / "images"
NERSEMBLE_GT_DIR = DATASETS_DIR / "NeRSembleGT" / "images"
TEST_FAST_GT_DIR = DATASETS_DIR / "TEST_fast" / "gt" / "images"

# Accessorized avatars, laid out as <root>/<accessory>/avatars/<subject>.
AVATARS_ACCESSORIZED_DIR = DATASETS_DIR / "AvatarsAccesorized"

# Default GT gallery root (override with --gt-dir).
DEFAULT_GT_DIR = AVATARS_GT_DIR
