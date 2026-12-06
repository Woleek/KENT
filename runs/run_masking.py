#!/usr/bin/env python
"""
Batch-run KENT masking over every subject of one accessory type.

In:  datasets/AvatarsAccesorized/<accessory>/avatars/<subject>/point_cloud.ply
GT:  datasets/Avatars/images/<subject>/*.png
Out: datasets/seed<N>/AvatarsMasked/<accessory>/<style>/<embedder_tag>/
         avatars/<subject>/  (point_cloud.ply, run_metadata.json, ...)
         renders/<subject>.png
         loo_results.tsv

<style> is the style prompt (spaces -> "_"), else the style image stem, else "no_style"
(or --run-name). <embedder_tag> is the embedder list with ":" -> "_", joined by "__".

Examples:
    uv run python runs/run_masking.py --accessory glasses --dry-run
    uv run python runs/run_masking.py --accessory glasses
    uv run python runs/run_masking.py --accessory glasses --config base.yaml --seed 1
    uv run python runs/run_masking.py --accessory glasses --subjects 017 306
    uv run python runs/run_masking.py --accessory glasses --monitor 25
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kent.config import (  # noqa: E402
    AVATARS_ACCESSORIZED_DIR,
    AVATARS_GT_DIR,
    DATASETS_DIR,
)

CONFIG_DIR = ROOT / "config" / "mask"
MASK_SCRIPT = ROOT / "scripts" / "mask_accessory.py"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_config(name: str) -> tuple[Path, dict]:
    """Resolve a config by bare name, stem, or path; return (path, parsed dict)."""
    candidates = [Path(name), CONFIG_DIR / name, CONFIG_DIR / f"{name}.yaml"]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve(), (yaml.safe_load(cand.read_text()) or {})
    available = ", ".join(sorted(p.name for p in CONFIG_DIR.glob("*.yaml")))
    raise SystemExit(f"config '{name}' not found. Available in {CONFIG_DIR}: {available}")


def style_name(cfg: dict) -> str:
    """Output subdir naming the style objective; mirrors KENT.style_subdir."""
    if cfg.get("style_prompt"):
        return str(cfg["style_prompt"]).replace(" ", "_")
    if cfg.get("style_image"):
        return Path(str(cfg["style_image"])).stem
    return "no_style"


def config_embedders(cfg: dict) -> list[str]:
    return [str(k) for k in (cfg.get("embedders") or ["adaface"])]


def embedder_tag(embedders: list[str]) -> str:
    """Output subdir naming the surrogate ensemble; mirrors KENT.embedder_tag."""
    return "__".join(k.replace(":", "_") for k in embedders)


def list_accessories() -> list[str]:
    if not AVATARS_ACCESSORIZED_DIR.is_dir():
        return []
    return sorted(
        d.name for d in AVATARS_ACCESSORIZED_DIR.iterdir()
        if (d / "avatars").is_dir()
    )


def discover_subjects(accessory: str) -> tuple[Path, list[str]]:
    """Subject IDs available for `accessory`."""
    acc_root = AVATARS_ACCESSORIZED_DIR / accessory / "avatars"
    if not acc_root.is_dir():
        found = list_accessories()
        raise SystemExit(
            f"accessory '{accessory}' not found at {acc_root}\n"
            f"available: {', '.join(found) if found else '(none)'}"
        )
    subjects = sorted(d.name for d in acc_root.iterdir() if (d / "point_cloud.ply").is_file())
    if not subjects:
        raise SystemExit(f"no subjects with point_cloud.ply under {acc_root}")
    return acc_root, subjects


def gt_reference(subject: str, gt_dir: Path) -> Path | None:
    """GT photo for `subject` (prefers '_08', else first alphabetically), or None."""
    d = gt_dir / subject
    if not d.is_dir():
        return None
    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not imgs:
        return None
    frontal = [p for p in imgs if p.stem.endswith("_08")]
    return frontal[0] if frontal else imgs[0]


def validate(subjects: list[str], acc_root: Path, gt_dir: Path) -> list[str]:
    """Report per-subject asset/GT status; return the subjects that are runnable."""
    runnable, missing_gt, fallback_cam = [], [], []
    for s in subjects:
        ref = gt_reference(s, gt_dir)
        if ref is None:
            missing_gt.append(s)
            continue
        if not ref.stem.endswith("_08"):
            fallback_cam.append((s, ref.name))
        runnable.append(s)

    print(f"  accessory dir : {acc_root}")
    print(f"  GT dir        : {gt_dir}")
    print(f"  subjects      : {len(subjects)} found, {len(runnable)} runnable")
    if fallback_cam:
        print("  ! no '_08' frontal camera — falling back to first alphabetically:")
        for s, fn in fallback_cam:
            print(f"      {s} -> {fn}")
    if missing_gt:
        print(f"  ! NO GT gallery, will be skipped: {', '.join(missing_gt)}")
    return runnable


def build_batch_command(
    *,
    config_path: Path,
    avatars_root: Path,
    subjects: list[str],
    out_dir: Path,
    gt_dir: Path,
    seed: int,
    iterations: int | None,
    monitor_every: int | None,
    embedders: list[str] | None = None,
) -> list[str]:
    """One mask_accessory.py command for a whole fold; shared models load once and `subjects` run in a loop."""
    cmd = [
        "uv", "run", "python", str(MASK_SCRIPT),
        "--config", str(config_path),
        "--avatars-root", str(avatars_root),
        "--subject-ids", *subjects,
        "--gt-dir", str(gt_dir),
        "--output-dir", str(out_dir),
        "--seed", str(seed),
    ]
    if embedders:
        cmd += ["--embedders", *embedders]
    if iterations is not None:
        cmd += ["--iterations", str(iterations)]
    if monitor_every is not None:
        cmd += ["--monitor-every", str(monitor_every)]
    return cmd


ANSI = re.compile(r"\x1b\[[0-9;]*m")
VERIFY_SCRIPT = ROOT / "scripts" / "verify_avatar_simple.py"
CLEAN_AVATARS_DIR = DATASETS_DIR / "Avatars" / "avatars"


def reference_render(subject: str, accessory: str, ref: str) -> Path | None:
    """Pre-rendered frontal reference for `subject` ("clean" or "acc_init"), or None."""
    p = {
        "clean": DATASETS_DIR / "Avatars" / "renders" / f"{subject}.png",
        "acc_init": AVATARS_ACCESSORIZED_DIR / accessory / "renders" / f"{subject}.png",
    }[ref]
    return p if p.is_file() else None


def run_eval(
    avatar_dir: Path,
    subject: str,
    embedder: str,
    gt_dir: Path,
    render_image: Path | None = None,
) -> tuple[float | None, float | None]:
    """1:1 verification against the subject's GT photo; returns (cosine, threshold), None if no face.
    Uses `render_image` if given, else renders `avatar_dir`."""
    src = ["--render-image", str(render_image)] if render_image else ["--avatar-dir", str(avatar_dir)]
    cmd = [
        "uv", "run", "python", str(VERIFY_SCRIPT),
        *src,
        "--gt-images", str(gt_dir / subject),
        "--embedder", embedder,
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    txt = ANSI.sub("", r.stdout + r.stderr)
    # Negative cosines must match.
    cos_m = re.search(r"Cosine sim\s*:\s*(N/A|-?[0-9.]+)", txt)
    thr_m = re.search(r"Threshold\s*:\s*(-?[0-9.]+)", txt)
    cos = float(cos_m.group(1)) if cos_m and cos_m.group(1) != "N/A" else None
    thr = float(thr_m.group(1)) if thr_m else None
    return cos, thr


def loo_folds(pool: list[str]) -> list[tuple[str, list[str]]]:
    """Leave-one-out plan: (holdout, train-on-the-rest) per surrogate."""
    return [(ho, [m for m in pool if m != ho]) for ho in pool]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accessory", default="glasses", help="accessory type (dir under AvatarsAccesorized/)")
    ap.add_argument("--config", default="style.yaml", help="config name/path under config/mask/")
    ap.add_argument("--seed", type=int, default=0, help="seed; also names the datasets/seed<N> output root")
    ap.add_argument("--subjects", nargs="*", default=None, help="subject subset (default: all discovered)")
    ap.add_argument("--gt-dir", type=Path, default=AVATARS_GT_DIR, help="GT gallery root")
    ap.add_argument("--iterations", type=int, default=None, help="override the config's iteration count")
    ap.add_argument(
        "--monitor", nargs="?", type=int, const=10, default=None, metavar="N",
        help="write monitor.jsonl every N steps (default 10 when the flag is given); off otherwise",
    )
    ap.add_argument("--dry-run", action="store_true", help="3 iterations on the first subject only")
    ap.add_argument("--list", action="store_true", help="list accessories and subjects, then exit")
    ap.add_argument("--rerun", action="store_true", help="redo subjects even if their output PLY already exists (default: skip)")
    ap.add_argument("--print-only", action="store_true", help="print commands without running them")
    ap.add_argument(
        "--loo", action="store_true",
        help="leave-one-out fold plan: one attack per surrogate, training on the other 3. "
             "Masking only; pass --eval to also verify held-out transfer.",
    )
    ap.add_argument("--holdout", default=None, metavar="MODEL", help="run a single LOO fold holding out MODEL")
    ap.add_argument("--eval", action="store_true", help="verify each result against the subject's GT photo")
    ap.add_argument(
        "--run-name", default=None, metavar="NAME",
        help="output subdir under AvatarsMasked/<accessory>/ in place of the config's style name "
             "(e.g. ablation/no_vgg); needed when several configs share one style prompt",
    )
    args = ap.parse_args()

    if args.list:
        print(f"accessories under {AVATARS_ACCESSORIZED_DIR}:")
        for acc in list_accessories():
            _, subs = discover_subjects(acc)
            print(f"  {acc}: {len(subs)} subjects -> {', '.join(subs)}")
        return 0

    config_path, cfg = load_config(args.config)
    acc_root, subjects = discover_subjects(args.accessory)
    pool = config_embedders(cfg)

    if args.loo:
        folds = loo_folds(pool)
    elif args.holdout:
        if args.holdout not in pool:
            raise SystemExit(f"--holdout '{args.holdout}' not in config pool: {', '.join(pool)}")
        folds = [(args.holdout, [m for m in pool if m != args.holdout])]
    else:
        folds = [(None, pool)]
    do_eval = args.eval

    style = style_name(cfg)
    run_root = DATASETS_DIR / f"seed{args.seed}" / "AvatarsMasked" / args.accessory / (args.run_name or style)

    iterations = args.iterations
    if args.dry_run:
        iterations = iterations or 3

    print("=" * 78)
    print(f"KENT batch masking — accessory={args.accessory}  config={config_path.name}  seed={args.seed}")
    print("=" * 78)
    print(f"  config style  : {style}")
    print(f"  surrogate pool: {', '.join(pool)}")
    if args.loo or args.holdout:
        print(f"  protocol      : leave-one-out, {len(folds)} fold(s)")
        for ho, tr in folds:
            print(f"      holdout {ho:<11} train {'+'.join(tr)}")
    else:
        print("  protocol      : full ensemble (no holdout)")
    print(f"  iterations    : {iterations if iterations is not None else cfg.get('iterations', '(config default)')}")
    _mon = args.monitor if args.monitor is not None else cfg.get("monitor_every", 0)
    print(f"  monitor.jsonl : {f'every {_mon} steps' if _mon else 'off'}")
    print(f"  eval          : {'on (vs GT photo)' if do_eval else 'off'}")
    print(f"  output root   : {run_root}")
    runnable = validate(subjects, acc_root, args.gt_dir)

    if args.subjects:
        requested = set(args.subjects)
        unknown = requested - set(runnable)
        if unknown:
            print(f"  ! requested but unavailable: {', '.join(sorted(unknown))}")
        runnable = [s for s in runnable if s in requested]

    if args.dry_run:
        runnable = runnable[:1]
        print(f"\n  DRY RUN: {iterations} iterations on subject {runnable[0] if runnable else '(none)'}")

    if not runnable:
        print("\nnothing to run.")
        return 1

    n_jobs = len(folds) * len(runnable)
    print(f"\nrunning {len(folds)} fold(s) x {len(runnable)} subject(s) = {n_jobs} job(s) "
          f"— one process per fold, shared models (FR/CLIP/VGG) loaded once per fold\n")

    tsv = run_root / "loo_results.tsv"
    all_rows = load_results_tsv(tsv)
    on_disk_keys = set(all_rows.keys())
    if all_rows:
        print(f"  resuming     : {len(all_rows)} result(s) already in {tsv}")

    failures: list[tuple[str, int]] = []
    baseline_cache: dict[tuple[str, str, str], float | None] = {}
    t_start = time.time()

    # One subprocess per fold; subjects in a fold share the surrogate ensemble.
    for fold_idx, (holdout, train) in enumerate(folds, 1):
        out_root = run_root / embedder_tag(train)

        def _out_ply(subject: str, _root: Path = out_root) -> Path:
            return _root / "avatars" / subject / "point_cloud.ply"

        to_mask = [s for s in runnable if args.rerun or not _out_ply(s).is_file()]
        existing = [s for s in runnable if s not in to_mask]

        print("=" * 78)
        print(f"[fold {fold_idx}/{len(folds)}] "
              + (f"holdout={holdout}  " if holdout else "")
              + f"train={'+'.join(train)}")
        print(f"  out    : {out_root}")
        if existing:
            print(f"  skip   : {len(existing)} already masked -> {', '.join(existing)}")

        fold_failed: set[str] = set()
        if to_mask:
            cmd = build_batch_command(
                config_path=config_path,
                avatars_root=acc_root,
                subjects=to_mask,
                out_dir=out_root,
                gt_dir=args.gt_dir,
                seed=args.seed,
                iterations=iterations,
                monitor_every=args.monitor,
                embedders=train,
            )
            print(f"  mask   : {len(to_mask)} subject(s) -> {', '.join(to_mask)}")
            print(f"  cmd    : {' '.join(cmd)}")
            print("-" * 78, flush=True)
            if not args.print_only:
                t0 = time.time()
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                dt = time.time() - t0
                # Attribute failure per subject by PLY existence.
                for s in to_mask:
                    if not _out_ply(s).is_file():
                        fold_failed.add(s)
                        failures.append((f"{s}/{holdout or '-'}", rc))
                if fold_failed:
                    print(f"  FAILED (exit {rc}) after {dt:.1f}s: {', '.join(sorted(fold_failed))}")
                else:
                    print(f"  done in {dt:.1f}s -> {out_root}")
        else:
            print("  mask   : all subjects already exist, skipping")

        if not do_eval or args.print_only:
            continue

        # Held-out eval against the clean and unoptimized-accessory references; cached rows are reused.
        ev_models = [holdout] if holdout else train
        for subject in runnable:
            if subject in fold_failed:
                continue
            avatar_dir = acc_root / subject
            skipped = subject in existing
            for m in ev_models:
                row_key = (subject, holdout or "-", m, "+".join(train))
                if skipped and row_key in all_rows:
                    r = all_rows[row_key]
                    print(f"  EVAL {subject} {m}: cached -> {r['verdict']}   "
                          f"Δvs_clean={_f(r['d_clean'],'+.4f')} Δvs_acc_init={_f(r['d_acc'],'+.4f')}")
                    continue

                for ref_name, ref_dir in (("clean", CLEAN_AVATARS_DIR / subject), ("acc_init", avatar_dir)):
                    key = (subject, m, ref_name)
                    if key not in baseline_cache:
                        png = reference_render(subject, args.accessory, ref_name)
                        c, _ = run_eval(ref_dir, subject, m, args.gt_dir, render_image=png)
                        baseline_cache[key] = c
                cos, thr = run_eval(out_root / "avatars" / subject, subject, m, args.gt_dir)
                b_clean = baseline_cache[(subject, m, "clean")]
                b_acc = baseline_cache[(subject, m, "acc_init")]
                r = dict(
                    subject=subject, holdout=holdout or "-", model=m, train="+".join(train),
                    cos=cos, thr=thr, clean=b_clean, acc_init=b_acc,
                    d_clean=None if (cos is None or b_clean is None) else cos - b_clean,
                    d_acc=None if (cos is None or b_acc is None) else cos - b_acc,
                    verdict="NA" if (cos is None or thr is None) else ("DODGE" if cos <= thr else "VERIFY"),
                )
                all_rows[row_key] = r
                if row_key in on_disk_keys:
                    rewrite_results_tsv(tsv, all_rows)
                else:
                    append_result_tsv(tsv, r)
                    on_disk_keys.add(row_key)
                print(f"  EVAL {subject} {m}: cos={_f(cos)} thr={_f(thr)} -> {r['verdict']}   "
                      f"Δvs_clean={_f(r['d_clean'],'+.4f')} Δvs_acc_init={_f(r['d_acc'],'+.4f')}")

    print("=" * 78)
    ok = n_jobs - len(failures)
    print(f"finished in {time.time() - t_start:.1f}s — {ok}/{n_jobs} ok")
    if failures:
        print("failures: " + ", ".join(f"{s} (exit {rc})" for s, rc in failures))

    if all_rows:
        print()
        print_results(sorted(all_rows.values(), key=lambda r: (r["subject"], r["holdout"], r["model"])))
        print(f"\nresults tsv: {tsv}")

    print(f"outputs: {run_root}")
    print("=" * 78)
    return 1 if failures else 0


TSV_COLS = ["subject", "holdout", "model", "train", "cos", "thr", "clean", "acc_init", "d_clean", "d_acc", "verdict"]
TSV_NUMERIC_COLS = {"cos", "thr", "clean", "acc_init", "d_clean", "d_acc"}


def load_results_tsv(path: Path) -> dict[tuple[str, str, str, str], dict]:
    """Load prior results keyed by (subject, holdout, model, train)."""
    if not path.is_file():
        return {}
    rows: dict[tuple[str, str, str, str], dict] = {}
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            vals = line.rstrip("\n").split("\t")
            r = dict(zip(header, vals))
            for c in TSV_NUMERIC_COLS:
                r[c] = float(r[c]) if r.get(c) else None
            rows[(r["subject"], r["holdout"], r["model"], r["train"])] = r
    return rows


def _tsv_line(r: dict) -> str:
    return "\t".join("" if r[c] is None else str(r[c]) for c in TSV_COLS) + "\n"


def append_result_tsv(path: Path, row: dict) -> None:
    """Append one row, writing the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.is_file()
    with open(path, "a") as f:
        if is_new:
            f.write("\t".join(TSV_COLS) + "\n")
        f.write(_tsv_line(row))


def rewrite_results_tsv(path: Path, rows: dict[tuple[str, str, str, str], dict]) -> None:
    """Rewrite the whole TSV (used when a row is replaced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (r["subject"], r["holdout"], r["model"]))
    with open(path, "w") as f:
        f.write("\t".join(TSV_COLS) + "\n")
        for r in ordered:
            f.write(_tsv_line(r))


def _f(v: float | None, fmt: str = ".4f") -> str:
    return "  n/a " if v is None else format(v, fmt)


def print_results(rows: list[dict]) -> None:
    """Print the held-out results table."""
    print("held-out transfer (cos vs the subject's real GT photo)")
    hdr = f"{'subj':<6}{'holdout':<12}{'clean':>8}{'acc_init':>10}{'masked':>9}{'thr':>8}{'Δvs_clean':>11}{'Δvs_acc':>9}  verdict"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['subject']:<6}{r['holdout']:<12}{_f(r['clean']):>8}"
              f"{_f(r['acc_init']):>10}{_f(r['cos']):>9}{_f(r['thr']):>8}"
              f"{_f(r['d_clean'],'+.4f'):>11}{_f(r['d_acc'],'+.4f'):>9}  {r['verdict']}")
    vals = [r["d_acc"] for r in rows if r["d_acc"] is not None]
    if vals:
        print("-" * len(hdr))
        print(f"mean Δvs_acc_init = {sum(vals)/len(vals):+.4f}   "
              f"dodged {sum(1 for r in rows if r['verdict']=='DODGE')}/{len(rows)}")


if __name__ == "__main__":
    raise SystemExit(main())
