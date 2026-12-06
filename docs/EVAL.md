# Evaluation

This is the evaluation protocol of the paper. Every experiment uses four-fold leave-one-recognizer-out evaluation over IR152, IRSE50, MobileFace and FaceNet (`ir152`, `irse50`, `mobileface`, `facenet`): KENT is optimized against three recognizers and tested on the held-out one, with per-recognizer thresholds calibrated on LFW at FAR 1e-3. Faces in renders are detected and aligned with SCRFD (InsightFace `buffalo_l`). Renders are 960x540 on a white background (fovy 20, radius 1).

## 1. Optimize every subject and fold

```bash
make mask_dataset
```

This runs `runs/run_masking.py --loo` with `config/mask/style.yaml`, the paper's main setting: all accessory parameters, K = 5 sampled poses per step, 300 Adam steps, "Fire" style and "glasses" object prompts. It optimizes every subject in `datasets/AvatarsAccesorized/glasses/avatars/` once per fold and writes the masked avatars to `datasets/seed42/AvatarsMasked/glasses/Fire/<three trained recognizers>/avatars/<subject>/`. Subjects that already have an output are skipped.

## 2. Get the subject photos

Besides the photo KENT optimizes against, the evaluation needs the subject's other photos in `datasets/Avatars/images/<subject>/`. `make prepare_avatar` writes them; for subjects that already have an avatar, such as the included 306, fetch only the photos (needs NeRSemble access, see [SETUP.md](SETUP.md#4-avatars-and-subject-photos)):

```bash
make prepare_photos PREPARE_SUBJECT_IDS="306"
```

## 3. Render and score

```bash
make eval_produce    # frontal render + 9x9 view grid per subject and fold
make eval_score      # all metrics
```

`eval_produce` renders each masked avatar from `KENT_ROOT` (default `datasets/seed42/AvatarsMasked/glasses/Fire`) into `eval/results/masked/kent/<fold>/<subject>/`. `eval_score` scores each fold with its held-out recognizer and writes `eval/results/tables/<metric>.tsv` (per fold and subject) and `<metric>_summary.tsv` (per fold). `EVAL_METRICS` selects metrics, `EVAL_RESULTS_DIR` moves the results. For a subset:

```bash
uv run python -m eval.run --method kent --mode score --metrics 1to1 vrl --folds ir152 --subjects 306
uv run python -m eval.run --help
```

### References

One frontal photo per subject (camera `_08`) is the reference KENT optimizes against and is never used for evaluation.

- **Verification photo**: a second photo from the same camera, taken at another instant (the one farthest in time).
- **Prototype** (identification and viewpoint metrics): the mean L2-normalized embedding of the remaining photos, excluding those from the optimization photo's instant.
- **Quality reference**: the frontal render of the unmodified avatar without the accessory (`datasets/Avatars/avatars/<subject>/`).

### Metrics

| Paper metric | `--metrics` | Definition |
|---|---|---|
| Protection rate (PR), margin | `1to1` | PR: fraction of subjects whose frontal render has cosine similarity to the verification photo below the held-out threshold. Margin: mean similarity minus threshold, negative when protected. Summary columns `protection_rate`, `mean_margin`. |
| Re@1, Re@50 | `rank_k` | The frontal render is ranked by cosine similarity against a gallery of all subject prototypes and ~10k CelebA distractor identities; Re@n is the fraction of probes whose true identity is among the n nearest entries. |
| op-leak, VRL-AUC | `vrl` | Each avatar is rendered over a 9x9 yaw-pitch grid within ±0.5 rad and each view is compared with the prototype. The fraction of views verified as the subject, as a function of the threshold, is the leakage curve. op-leak is its value at the calibrated threshold; VRL-AUC is its area from that threshold to 1, normalized by the interval length. Columns `op_leak_rate`, `vrl_auc`. |
| mod-area | `mod_area` | Percentage of visible face pixels whose maximum per-channel change exceeds 0.01 (colors in [0, 1]). |
| SSIM, PSNR, LPIPS | `ssim`, `psnr`, `lpips` | Frontal face crop against the quality reference (box detected on the reference, padded 35%, 256 px; LPIPS with AlexNet). |
| KID | `kid` | Kernel Inception Distance (x100) between the protected face crops and crops of the subjects' real photos (up to 3 per subject). |

### CelebA distractors

`rank_k` reads `datasets/CelebA/gallery_emb_<model>.pt`. Without them it ranks among the subject prototypes only and warns. To build them, download `img_align_celeba/` and `identity_CelebA.txt` from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) into `datasets/CelebA/`, then run:

```bash
make build_distractors
```

It embeds the first image of each of the 10,177 CelebA identities with each model and skips models whose cache already exists.

### Adding a method

Every subfolder of `eval/methods/` is registered as a method. A method writes `frontal.png` (and optionally `vrl_grid/view_<i>.png`) to `eval/results/masked/<method>/<fold>/<subject>/` and is then scored with the same command and `--method <name>`. See `eval/methods/kent/__init__.py`.

## Single avatar

```bash
make verify_avatar_simple AVATAR_DIR=<avatar dir> AVATAR_ID=306 VERIFY_EMBEDDER=ir152   # frontal vs. the _08 photo
make verify_avatar_grid   AVATAR_DIR=<avatar dir> AVATAR_ID=306 VERIFY_EMBEDDER=ir152   # 9x9 views, each vs. its most similar photo
```

## Thresholds

The thresholds are set in `src/kent/models/<model>/__init__.py`. To recalibrate one (needs LFW, see [SETUP.md](SETUP.md#5-lfw-optional)):

```bash
make calibrate_threshold CALIBRATE_MODEL=ir152
```
