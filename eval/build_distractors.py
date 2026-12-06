"""Build the CelebA distractor gallery for rank-K: one image per CelebA identity, embedded with each FR model.

Reads ``<celeba-dir>/identity_CelebA.txt`` and ``<celeba-dir>/img_align_celeba/`` (the aligned CelebA
release) and writes ``<out-dir>/gallery_emb_<model>.pt``: ``{"embeddings": {"<img>.jpg": float32[512]},
"identities": {"<img>.jpg": "<identity>"}, "model", "variant"}``, L2-normalized, skipping images with no
detected face. The first image listed for each identity is used (10,177 identities). Existing caches
are skipped.

    uv run python -m eval.build_distractors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from kent import config

MODELS = [("ir152", "r152"), ("irse50", "ir_se50"), ("mobileface", None), ("facenet", "vggface2")]
DEFAULT_CELEBA_DIR = config.DATASETS_DIR / "CelebA"


def one_per_identity(celeba_dir: Path) -> dict[str, str]:
    """``{identity: first image listed for it}`` from identity_CelebA.txt."""
    pairs = [ln.split() for ln in (celeba_dir / "identity_CelebA.txt").read_text().splitlines() if ln.strip()]
    seen: dict[str, str] = {}
    for img, ident in pairs:
        if ident not in seen:
            seen[ident] = img
    return seen


def main() -> None:
    from kent.models import get_verification_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--celeba-dir", type=Path, default=DEFAULT_CELEBA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_CELEBA_DIR)
    ap.add_argument("--limit", type=int, default=0, help="0 = all identities")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    items = sorted(one_per_identity(args.celeba_dir).items())  # (identity, img)
    if args.limit:
        items = items[: args.limit]
    print(f"CelebA gallery: {len(items)} identities (one image each)")
    img_dir = args.celeba_dir / "img_align_celeba"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, variant in MODELS:
        out = args.out_dir / f"gallery_emb_{name}.pt"
        if out.exists():
            print(f"-- {name}: cache exists, skipping ({out})")
            continue
        model = get_verification_model(name, args.device, variant)
        emb_map: dict[str, np.ndarray] = {}
        id_map: dict[str, str] = {}
        buf_imgs: list[torch.Tensor] = []
        buf_keys: list[str] = []
        buf_ids: list[str] = []

        def flush() -> None:
            if not buf_imgs:
                return
            for key, ident, e in zip(buf_keys, buf_ids, model.embed_batch(buf_imgs)):
                if e is None:
                    continue
                v = e.squeeze(0)
                emb_map[key] = (v / v.norm()).detach().cpu().numpy().astype(np.float32)
                id_map[key] = ident
            buf_imgs.clear()
            buf_keys.clear()
            buf_ids.clear()

        for ident, img in tqdm(items, desc=name):
            arr = cv2.imread(str(img_dir / img))
            if arr is None:
                continue
            buf_imgs.append(torch.from_numpy(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).float().div(255.0).to(args.device))
            buf_keys.append(img)
            buf_ids.append(ident)
            if len(buf_imgs) >= args.batch_size:
                flush()
        flush()
        torch.save({"embeddings": emb_map, "identities": id_map, "model": name, "variant": variant}, out)
        print(f"   {name}: {len(emb_map)}/{len(items)} embedded -> {out}")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
