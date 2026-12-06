# Setup

## Requirements

- Python 3.12+
- CUDA GPU, CUDA 12.x toolkit, `gcc`/`g++` (`diff-gaussian-rasterization` is built from source)
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

## 1. Clone and install

```bash
git clone --recurse-submodules https://github.com/Woleek/KENT
cd KENT
make install
```

If you cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.

`make install` runs `uv sync --dev` and installs `chumpy` from `external/GaussianAvatars/chumpy/` (not on PyPI). To build new avatars, use `make install_prepare` instead, which also installs `nvdiffrast` for VHAP.

## 2. FLAME model

GaussianAvatars and VHAP need the FLAME 2023 head model, which may not be redistributed. Register at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de), download **FLAME 2023** and the **FLAME vertex masks**, and copy `flame2023.pkl` and `FLAME_masks.pkl` into both:

```
external/GaussianAvatars/flame_model/assets/flame/
external/VHAP/asset/flame/
```

## 3. Face recognition models

| Model | File | Source |
|---|---|---|
| IR-152 | `models/ir152.pth` | DiffAM [assets.zip](https://drive.google.com/file/d/1IKiWLv99eUbv3llpj-dOegF3O7FWW29J), `assets/models/ir152.pth` |
| IRSE-50 | `models/irse50.pth` | same archive, `assets/models/irse50.pth` |
| MobileFaceNet | `models/mobile_face.pth` | same archive, `assets/models/mobile_face.pth` |
| FaceNet (VGGFace2) | automatic | downloaded by `facenet-pytorch` |
| InsightFace `buffalo_l` detector | automatic | downloaded to `~/.insightface` |

Check what is installed:

```bash
make models     # validates ir152, irse50, mobileface
```

CLIP ViT-B/32 (open_clip) and VGG19 (torchvision) are downloaded on first use.

## 4. Avatars and subject photos

Subject photos are read from `datasets/Avatars/images/<subject>/`. KENT optimizes against the frontal-camera photo (file ending `_08`); the evaluation ([EVAL.md](EVAL.md)) uses the other photos.

To build avatars, request NeRSemble access at [tobias-kirschstein.github.io/nersemble](https://tobias-kirschstein.github.io/nersemble/), and give the `nersemble-data` downloader the URL you receive, either in `~/.config/nersemble_data/.env` (`NERSEMBLE_DATA_URL=<url>`) or as an environment variable, then run:

```bash
make prepare_avatar PREPARE_SUBJECT_IDS="306"
```

This downloads the subject, fits FLAME with VHAP, trains the GaussianAvatars model and extracts the photos, writing `datasets/Avatars/{avatars,images}/<subject>/`. Subject 306 ships with the repository: the trained avatar, its frontal photo, the avatar wearing the glasses and a KENT result.

To get only a subject's photos (for evaluation), without tracking or training:

```bash
make prepare_photos PREPARE_SUBJECT_IDS="306"
```

It saves 22 photos of the subject to `datasets/Avatars/images/<subject>/`.

## 5. LFW (optional)

The verification thresholds are already set in `src/kent/models/`. To recalibrate them, download LFW in the Kaggle layout ([LFW - People](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset): `lfw-deepfunneled/lfw-deepfunneled/`, `pairs.csv`, `matchpairsDevTest.csv`, `mismatchpairsDevTest.csv`) into `data/lfw/`, then run `make calibrate_threshold CALIBRATE_MODEL=<model>`.
