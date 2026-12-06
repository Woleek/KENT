# KENT: Accessory-Based Identity Masking for Privacy-Preserving 3D Facial Avatars

[![arXiv](https://img.shields.io/badge/arXiv-2612.01474-b31b1b.svg)](https://arxiv.org/abs/2612.01474)
[![Project page](https://img.shields.io/badge/Project-page-d2452b.svg)](https://woleek.github.io/KENT/)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)

Photorealistic head avatars show their subject's face in every frame they render, so face recognition (FR) can identify them. Most facial-privacy methods protect a face by modifying it, which removes the resemblance the avatar exists to provide.

![KENT teaser](docs/figures/teaser.png)

*With plain glasses, the avatar is recognized as its subject; with the same glasses optimized by KENT and stylized as "fire", it is not, from the front or turned. Scores are FaceNet cosine similarity to the photo on file (threshold 0.498); neither FaceNet nor this photo is used during optimization.*

KENT leaves the face unmodified and optimizes only an accessory the avatar wears (e.g. glasses). All parameters of the accessory's Gaussians (position, color, scale, rotation, opacity) are optimized to lower the rendered avatar's similarity to a photo of the subject, under an ensemble of FR models and sampled camera poses. An optional CLIP-guided stylization from a text prompt makes the accessory look deliberately chosen.

![KENT pipeline](docs/figures/pipeline.png)

*Each step renders the avatar at K sampled poses with the current and the initial accessory. An identity loss compares the render with the photo under three surrogate recognizers, CLIP losses align the change with the style prompt, a VGG content loss keeps the render close to the initial one, and a total-variation term smooths the accessory parameters. The weighted gradients drive an Adam step, followed by a bound on Gaussian growth.*

## Quick start

The repository includes a sample of NeRSemble subject 306:

| Path | Content |
|---|---|
| `datasets/Avatars/avatars/306/` | trained avatar |
| `datasets/Avatars/images/306/0_00001_08.png` | photo of the subject that KENT optimizes against |
| `datasets/assets/glasses.ply` | glasses |
| `datasets/AvatarsAccesorized/glasses/avatars/306/` | avatar wearing the glasses, the input to KENT |
| `datasets/seed42/AvatarsMasked/glasses/Fire/ir152__irse50__mobileface/avatars/306/` | KENT result with the "Fire" style, optimized against IR152, IRSE50 and MobileFace |

The three avatars share one `flame_param.npz` through symlinks.

**1. Install.** Clone and install, then download the FLAME model and the FR checkpoints as described in [docs/SETUP.md](docs/SETUP.md).

```bash
git clone --recurse-submodules https://github.com/Woleek/KENT
cd KENT
make install
make models     # check that the FR checkpoints are in place
```

**2. Put the glasses on the avatar (optional).** The sample already includes the avatar wearing the glasses. To place an accessory yourself, position it in the GUI, bind it to the FLAME mesh, and click **Export Scene**. This writes `datasets/AvatarsAccesorized/glasses/avatars/306/point_cloud.ply`.

```bash
make align_accessory
```

**3. Run KENT** on the sample avatar (adversarial optimization with the "Fire" style, `config/mask/style.yaml`):

```bash
make style
```

It writes the masked `point_cloud.ply` to `datasets/seed42/Styled_ir152__irse50__mobileface__facenet/Fire/avatars/306/` and a frontal render to `.../Fire/renders/306.png`. Every config option can be overridden on the command line of `scripts/mask_accessory.py` (`--help` lists them).

**4. Check the result.** Verify the included result against the subject's photo with FaceNet, the model it was not optimized against, and open it in the viewer:

```bash
make verify_avatar_simple AVATAR_DIR=datasets/seed42/AvatarsMasked/glasses/Fire/ir152__irse50__mobileface/avatars/306 VERIFY_EMBEDDER=facenet
make render_masked_avatar MASKED_AVATAR_DIR=datasets/seed42/AvatarsMasked/glasses/Fire/ir152__irse50__mobileface/avatars/306
```

To build avatars of other subjects, see [docs/SETUP.md](docs/SETUP.md). The full evaluation protocol (leave-one-out over FR models) is in [docs/EVAL.md](docs/EVAL.md).

## Repository structure

```
KENT/
├── src/kent/
│   ├── attack/        # optimization loop (clip_masker.py), FR ensemble, CLIP/VGG/TV losses, PLY I/O
│   ├── rendering/     # Gaussian model loading, cameras, FLAME binding
│   ├── models/        # FR models (ir152, irse50, mobileface, facenet, arcface, adaface)
│   └── pipeline/      # avatar preparation steps
├── scripts/           # CLI entry points (prepare, align, mask, verify, calibrate)
├── runs/              # batch / leave-one-out driver
├── eval/              # paper evaluation: rendering, metrics, CelebA distractors
├── config/            # YAML configs for masking and avatar preparation
├── docs/              # SETUP.md, EVAL.md
├── datasets/          # sample avatar, photo, glasses and result for subject 306
└── external/          # GaussianAvatars and VHAP (submodules)
```

## License

KENT's own code is released under the [MIT License](LICENSE). The GaussianAvatars and VHAP submodules, the FLAME model and the NeRSemble data, including the sample avatar and photo, are covered by their own licenses and terms of use.
