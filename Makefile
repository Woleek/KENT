export MAX_JOBS ?= 4

UV_BUILD_FLAGS = --no-build-isolation-package diff-gaussian-rasterization --no-build-isolation-package simple-knn

.PHONY: install install_prepare models lint format clean mask_dataset eval_produce eval_score build_distractors render_avatar run_aligner align_accessory render_avatar_with_accessory calibrate_threshold find_camera_range verify_avatar_simple verify_avatar_grid dodge style style-batch base render_masked_avatar list_nersemble prepare_avatar prepare_photos

install:
	uv sync --dev
	uv pip install --python .venv --link-mode copy external/GaussianAvatars/chumpy

install_prepare:
	uv sync --dev --group prepare
	uv pip install --python .venv --link-mode copy external/GaussianAvatars/chumpy

# Checks the downloaded FR checkpoints (FaceNet downloads itself on first use).
models:
	for m in ir152 irse50 mobileface; do uv run scripts/manage_fr_models.py validate --model $$m || exit 1; done

lint:
	uv run ty check src/ --extra-search-path external/GaussianAvatars
	uv run ty check scripts/ --extra-search-path external/GaussianAvatars

format:
	uv run ruff check --fix .

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .ruff_cache 2>/dev/null || true

# Masking runs

DATETIME ?= $(shell date +%Y%m%d_%H%M%S)

mask_dataset:
	mkdir -p runs/logs
	uv run python runs/run_masking.py \
	--accessory glasses \
	--config style.yaml \
	--loo \
	2>&1 | tee runs/logs/masking_$(DATETIME).log

# Paper evaluation (eval/): render the masked avatars of a LOO run, then score them.
# KENT_ROOT is the run_masking.py output dir; results go to eval/results/tables/.
KENT_ROOT ?= ./datasets/seed42/AvatarsMasked/glasses/Fire
EVAL_METRICS ?= 1to1 rank_k vrl lpips ssim psnr kid mod_area

eval_produce:
	KENT_ROOT=$(KENT_ROOT) uv run python -m eval.run --method kent --mode produce

eval_score:
	uv run python -m eval.run --method kent --mode score --metrics $(EVAL_METRICS)

# CelebA distractor gallery for rank_k (needs datasets/CelebA/{identity_CelebA.txt,img_align_celeba/})
build_distractors:
	uv run python -m eval.build_distractors

# Default avatar ID
AVATAR_ID ?= 306
GT_IMAGES_DIR ?= ./datasets/Avatars/images
AVATAR_DIR ?= ./datasets/AvatarsAccesorized/glasses/avatars/$(AVATAR_ID)

render_avatar:
	uv run python external/GaussianAvatars/local_viewer.py \
		--point_path $(AVATAR_DIR)/point_cloud.ply

# Accessory alignment GUI
ACCESSORY_PATH ?= ./datasets/assets/glasses.ply
# Accessory type name, derived from the ACCESSORY_PATH filename
ACCESSORY_NAME ?= $(basename $(notdir $(ACCESSORY_PATH)))
# Directory of subject subdirs
AVATARS_DIR ?= ./datasets/Avatars/avatars

run_aligner:
	uv run python scripts/align_accessory.py \
		--avatars-dir $(AVATARS_DIR) \
		--avatar-id $(AVATAR_ID) \
		--accessory-name $(ACCESSORY_NAME)

align_accessory:
	uv run python scripts/align_accessory.py \
		--avatars-dir $(AVATARS_DIR) \
		--avatar-id $(AVATAR_ID) \
		--accessory-path $(ACCESSORY_PATH) \
		--accessory-name $(ACCESSORY_NAME)

# Render avatar with accessory
AVATAR_WITH_ACCESSORY_DIR = ./datasets/AvatarsAccesorized/$(ACCESSORY_NAME)/avatars/$(AVATAR_ID)

render_avatar_with_accessory:
	uv run python external/GaussianAvatars/local_viewer.py \
		--point_path $(AVATAR_WITH_ACCESSORY_DIR)/point_cloud.ply

# Threshold calibration

CALIBRATE_MODEL ?= mobileface
CALIBRATE_VARIANT ?= 
CALIBRATE_FAR ?= 1e-3
CALIBRATE_BATCH_SIZE ?= 16

calibrate_threshold:
	uv run python scripts/calibrate_threshold.py \
		--model $(CALIBRATE_MODEL) \
		--far $(CALIBRATE_FAR) \
		--full-dataset \
		--batch-size $(CALIBRATE_BATCH_SIZE) \
		$(if $(CALIBRATE_VARIANT),--variant $(CALIBRATE_VARIANT))

# Masking methods

find_camera_range:
	uv run python scripts/find_camera_range.py \
		--avatar-dir $(AVATAR_DIR)

# Model: ir152, facenet, mobileface, irse50
VERIFY_EMBEDDER ?= ir152

verify_avatar_simple: # Reproduce standard 1:1 verification protocol
	uv run python scripts/verify_avatar_simple.py \
		--avatar-dir $(AVATAR_DIR) \
		--gt-images $(GT_IMAGES_DIR)/$(AVATAR_ID) \
		--embedder $(VERIFY_EMBEDDER)
# or pass --render-image <png> instead of --avatar-dir

verify_avatar_grid: # Check if avatar verifies against multiple GT images
	uv run python scripts/verify_avatar.py \
		--avatar-dir $(AVATAR_DIR) \
		--gt-images $(GT_IMAGES_DIR)/$(AVATAR_ID) \
		--n-grid 9 \
		--angle-range 0.5 \
		--embedder $(VERIFY_EMBEDDER)

# Geometry-driven adversarial dodge
dodge:
	uv run python scripts/mask_accessory.py \
		--config config/mask/dodge.yaml \
		--avatar-dir $(AVATAR_DIR)

# Style-guided masking (CLIP style transfer + dodge)
style:
	uv run python scripts/mask_accessory.py \
		--config config/mask/style.yaml \
		--avatar-dir $(AVATAR_DIR)

# Batch masking: several subjects in one process (avatar for subject S is <root>/<S>)
style-batch:
	uv run python scripts/mask_accessory.py \
		--config config/mask/style.yaml \
		--avatars-root ./datasets/AvatarsAccesorized/glasses/avatars \
		--subject-ids 306

# Base config (dodging only, no style transfer)
base:
	uv run python scripts/mask_accessory.py \
		--config config/mask/base.yaml \
		--avatar-dir $(AVATAR_DIR)

# MASKED_AVATAR_DIR: a masked avatar directory containing point_cloud.ply
render_masked_avatar:
	uv run python external/GaussianAvatars/local_viewer.py \
		--point_path $(MASKED_AVATAR_DIR)/point_cloud.ply

# Avatar preparation pipeline

PREPARE_SUBJECT_IDS ?= 306
PREPARE_JOBS ?= 1
# Set VHAP_ROOT to the path of your VHAP repo clone, or pass --vhap-root directly.

list_nersemble:
	nersemble-data list

prepare_avatar:
	uv run $(UV_BUILD_FLAGS) python scripts/prepare_avatar.py \
		--subject-ids $(PREPARE_SUBJECT_IDS) \
		--jobs $(PREPARE_JOBS) \
		--config config/prepare/default.yaml

# Subject photos only (for evaluation): downloads the GT cameras' images and extracts the photos, no tracking or training
prepare_photos:
	uv run python scripts/prepare_avatar.py \
		--subject-ids $(PREPARE_SUBJECT_IDS) \
		--config config/prepare/default.yaml \
		--steps download gt
