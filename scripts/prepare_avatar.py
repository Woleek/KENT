#!/usr/bin/env python
"""Prepare NeRSemble Gaussian avatars: download, VHAP, train, render, GT frames, cleanup."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import tyro
import yaml

from kent.config import GAUSSIAN_AVATARS_DIR, VHAP_DIR

sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))
from kent.pipeline.state import STEP_ORDER, PipelineState
from kent.pipeline.steps import (
    GT_CAMERAS,
    extract_gt_camera_frames,
    run_cleanup,
    run_download,
    run_gt,
    run_render,
    run_train,
    run_vhap,
)
from kent.pipeline.validation import log, pipeline_log, validate_preconditions


@dataclass
class JobResult:
    subject_id: str
    success: bool
    duration_s: float
    error: str | None = None


_batch_log = logging.getLogger("kent.batch")

DEFAULT_SEQUENCES = [
    "EMO-1-shout+laugh", "EMO-2-surprise+fear", "EMO-3-angry+sad", "EMO-4-disgust+happy",
    "EXP-2-eyes", "EXP-3-cheeks+nose", "EXP-4-lips", "EXP-5-mouth", "EXP-8-jaw-1", "EXP-9-jaw-2",
]

FLAME_ASSETS = GAUSSIAN_AVATARS_DIR / "flame_model" / "assets" / "flame" / "flame2023.pkl"


@dataclass
class PrepareAvatarConfig:
    """Avatar preparation pipeline configuration."""

    subject_ids: list[str]
    """NeRSemble participant IDs (e.g. ['306', '304'])"""

    sequences: list[str] = field(default_factory=lambda: list(DEFAULT_SEQUENCES))
    """Sequences to download and train on"""

    jobs: int = 1
    """Avatars to prepare concurrently (1 = sequential, >1 = parallel subprocesses)"""

    steps: list[str] = field(default_factory=lambda: list(STEP_ORDER))
    """Steps to run, in pipeline order (download|vhap|train|render|gt|cleanup). Without vhap, the
    download fetches only the images of the GT cameras, e.g. `--steps download gt` for the subject photos only"""

    start_from: Optional[str] = None
    """Re-run from this step inclusive (download|vhap|train|render|gt|cleanup)"""

    skip_vhap: bool = False
    """Skip VHAP; expect its output to already exist"""

    force_restart: bool = False
    """Ignore existing state and restart from scratch"""

    keep_raw: bool = False
    """Do not delete raw NeRSemble download in cleanup"""

    keep_vhap: bool = False
    """Do not delete VHAP workspace in cleanup"""

    keep_log: bool = False
    """Do not delete prepare.log in cleanup"""

    dataset_dir: Path = Path("/tmp/nersemble")
    """Root dataset directory (raw/, vhap/, avatars/ are created here)"""

    gt_dir: Optional[Path] = None
    """Directory for the subject photos, written to <gt_dir>/images/<id>/ (default: <dataset_dir>/gt)"""

    vhap_root: Optional[Path] = VHAP_DIR
    """Path to the VHAP repository"""

    vhap_landmark_source: Literal["star", "face-alignment"] = "star"
    """Landmark detector for VHAP tracking"""

    vhap_matting_method: Literal["background_matting_v2", "robust_video_matting"] = "background_matting_v2"
    """Foreground matting method ('background_matting_v2' needs the BACKGROUND sequence)"""

    vhap_run_eval: bool = True
    """Run VHAP evaluation after the sequential and global tracking stages"""

    vhap_log_media: bool = True
    """Save VHAP image grids and meshes during tracking"""

    vhap_resume: bool = True
    """Resume VHAP tracking from the latest checkpoint"""

    vhap_global_epochs: int = 30
    """Global optimisation epochs in VHAP tracking"""

    vhap_sequential_steps: int = 50
    """Steps per frame in VHAP sequential tracking"""

    yes: bool = False
    """Auto-accept the download confirmation prompt"""

    n_download_workers: int = 4
    """Parallel workers for nersemble-data download"""

    train_iterations: int = 30000
    """GaussianAvatars training iterations"""


def _yaml_to_cli_args(data: dict) -> list[str]:
    """Convert a flat YAML dict to a list of tyro-compatible CLI args."""
    args = []
    for key, value in data.items():
        if value is None:
            continue
        # PyYAML parses bare yes/no keys as bool
        if not isinstance(key, str):
            continue
        cli_key = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            args.append(cli_key if value else "--no-" + key.replace("_", "-"))
        elif isinstance(value, list):
            args.extend([cli_key] + [str(v) for v in value])
        else:
            args.extend([cli_key, str(value)])
    return args


def _cfg_to_cli_args(cfg: PrepareAvatarConfig, subject_id: str) -> list[str]:
    """Build CLI args for a single-subject child process (always --jobs 1)."""
    args: list[str] = [
        "--subject-ids", subject_id,
        "--jobs", "1",
        "--dataset-dir", str(cfg.dataset_dir),
        "--vhap-landmark-source", cfg.vhap_landmark_source,
        "--vhap-matting-method", cfg.vhap_matting_method,
        "--vhap-global-epochs", str(cfg.vhap_global_epochs),
        "--vhap-sequential-steps", str(cfg.vhap_sequential_steps),
        "--n-download-workers", str(cfg.n_download_workers),
        "--train-iterations", str(cfg.train_iterations),
        "--sequences", *cfg.sequences,
        "--steps", *cfg.steps,
    ]
    if cfg.start_from is not None:
        args += ["--start-from", cfg.start_from]
    if cfg.vhap_root is not None:
        args += ["--vhap-root", str(cfg.vhap_root)]
    if cfg.gt_dir is not None:
        args += ["--gt-dir", str(cfg.gt_dir)]
    if cfg.force_restart:
        args += ["--force-restart"]
    if cfg.skip_vhap:
        args += ["--skip-vhap"]
    if cfg.keep_raw:
        args += ["--keep-raw"]
    if cfg.keep_vhap:
        args += ["--keep-vhap"]
    if cfg.keep_log:
        args += ["--keep-log"]
    if cfg.yes:
        args += ["--yes"]
    if not cfg.vhap_run_eval:
        args += ["--no-vhap-run-eval"]
    if not cfg.vhap_log_media:
        args += ["--no-vhap-log-media"]
    if not cfg.vhap_resume:
        args += ["--no-vhap-resume"]
    return args


def _run_job(subject_id: str, cfg: PrepareAvatarConfig) -> JobResult:
    """Run one subject in a subprocess; its output is captured and prepare.log holds the full record."""
    start = time.monotonic()
    project_root = Path(__file__).resolve().parent.parent
    cmd = (
        ["uv", "run", "python", str(Path(__file__).resolve())]
        + _cfg_to_cli_args(cfg, subject_id)
    )

    _batch_log.info(f"[{subject_id}] starting ...")
    env = os.environ.copy()
    env["TQDM_DISABLE"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=project_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )

    tail_lines: deque[str] = deque(maxlen=60)
    stage_prefixes = tuple(f"[{step}]" for step in STEP_ORDER)
    stage_tokens = ("starting", "done", "already done", "FAILED")

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        tail_lines.append(line)
        if line.startswith(stage_prefixes) and any(token in line for token in stage_tokens):
            _batch_log.info(f"[{subject_id}] {line}")

    proc.wait()
    duration = time.monotonic() - start

    if proc.returncode == 0:
        _batch_log.info(f"[{subject_id}] done ({duration:.0f}s)")
        return JobResult(subject_id=subject_id, success=True, duration_s=duration)

    stderr_tail = "\n".join(list(tail_lines)[-5:])
    error_msg = f"exit {proc.returncode}" + (f": {stderr_tail}" if stderr_tail else "")
    _batch_log.error(f"[{subject_id}] FAILED (exit {proc.returncode}) — see prepare.log for details")
    return JobResult(subject_id=subject_id, success=False, duration_s=duration, error=error_msg)


def _run_batch(cfg: PrepareAvatarConfig) -> None:
    """Prepare subjects concurrently and print a summary."""
    if not _batch_log.handlers:
        _batch_log.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[batch] %(message)s"))
        _batch_log.addHandler(handler)
        _batch_log.propagate = False

    _batch_log.info(
        f"Starting {len(cfg.subject_ids)} subjects with {cfg.jobs} workers: "
        + ", ".join(cfg.subject_ids)
    )
    dataset_dir = cfg.dataset_dir.resolve()
    _batch_log.info("Monitor a single subject in another terminal:")
    for subject_id in cfg.subject_ids:
        log_path = dataset_dir / "avatars" / subject_id / "prepare.log"
        _batch_log.info(f"  tail -f {log_path}")

    results: list[JobResult] = []
    with ThreadPoolExecutor(max_workers=cfg.jobs) as pool:
        futures = {pool.submit(_run_job, sid, cfg): sid for sid in cfg.subject_ids}
        for future in as_completed(futures):
            results.append(future.result())

    succeeded = [result for result in results if result.success]
    failed = [result for result in results if not result.success]

    print("\n" + "=" * 60)
    print(f"Batch complete: {len(succeeded)}/{len(results)} succeeded")
    print("=" * 60)
    for result in succeeded:
        print(f"  OK    {result.subject_id:<12}  {result.duration_s:.0f}s")
    for result in failed:
        print(f"  FAIL  {result.subject_id:<12}  {result.duration_s:.0f}s  — {result.error}")
    print("=" * 60)

    if failed:
        sys.exit(1)


def _run_single(subject_id: str, cfg: PrepareAvatarConfig) -> None:
    """Run the full prepare pipeline for one subject."""
    # NeRSemble subject dirs are zero-padded to 3 digits
    if subject_id.isdigit():
        subject_id = subject_id.zfill(3)

    vhap_root = cfg.vhap_root.resolve() if cfg.vhap_root else None

    dataset_dir = cfg.dataset_dir.resolve()
    reconst_dir = dataset_dir
    gt_dir = cfg.gt_dir.resolve() if cfg.gt_dir is not None else dataset_dir / "gt"

    raw_data_dir = dataset_dir / "raw"
    vhap_dir = dataset_dir / "vhap"

    state_dir = dataset_dir / "avatars" / subject_id
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / ".prepare_state.json"

    unknown = [s for s in cfg.steps if s not in STEP_ORDER]
    if unknown:
        raise ValueError(f"Unknown step(s) {unknown}. Choose from: {STEP_ORDER}")
    photos_only = "vhap" not in cfg.steps

    validate_preconditions(
        subject_id=subject_id,
        sequences=cfg.sequences,
        vhap_dir=vhap_dir,
        skip_vhap=cfg.skip_vhap,
        vhap_root=vhap_root,
        flame_assets_path=FLAME_ASSETS,
        check_vhap=not photos_only,
    )

    if cfg.force_restart or not state_path.exists():
        state = PipelineState(
            subject_id=subject_id,
            sequences=cfg.sequences,
            raw_data_dir=str(raw_data_dir),
            vhap_dir=str(vhap_dir),
        )
    else:
        state = PipelineState.load(state_path)
        log.info(f"Resuming from state: completed={state.completed_steps}")
        if state.sequences != cfg.sequences:
            log.warning(
                f"CLI --sequences {cfg.sequences} differs from saved state "
                f"{state.sequences}. Using saved state. Pass --force-restart to override."
            )

    if cfg.start_from is not None:
        if cfg.start_from not in STEP_ORDER:
            raise ValueError(
                f"Unknown step '{cfg.start_from}'. Choose from: {STEP_ORDER}"
            )
        state.reset_from(cfg.start_from)
        log.info(f"Reset to run from '{cfg.start_from}' inclusive")

    def _run_vhap_step() -> None:
        if cfg.skip_vhap:
            log.info("[skip] --skip-vhap is set")
            return
        if vhap_root is None:
            raise RuntimeError("--vhap-root must be set when VHAP is enabled")
        run_vhap(
            state,
            vhap_root=vhap_root,
            state_path=state_path,
            landmark_source=cfg.vhap_landmark_source,
            matting_method=cfg.vhap_matting_method,
            run_eval=cfg.vhap_run_eval,
            log_media=cfg.vhap_log_media,
            resume=cfg.vhap_resume,
            global_epochs=cfg.vhap_global_epochs,
            sequential_steps=cfg.vhap_sequential_steps,
        )

    steps = {
        "download": lambda: run_download(
            state,
            n_download_workers=cfg.n_download_workers,
            yes=cfg.yes,
            cameras=[serial for serial, _ in GT_CAMERAS] if photos_only else None,
            assets=["images"] if photos_only else None,
        ),
        "vhap": _run_vhap_step,
        "train": lambda: run_train(
            state, reconst_dir=reconst_dir, train_iterations=cfg.train_iterations
        ),
        "render": lambda: run_render(subject_id=subject_id, reconst_dir=reconst_dir),
        "gt": lambda: (extract_gt_camera_frames(state) if photos_only else None, run_gt(state, gt_dir=gt_dir)),
        "cleanup": lambda: run_cleanup(
            state,
            reconst_dir=reconst_dir,
            keep_raw=cfg.keep_raw,
            keep_vhap=cfg.keep_vhap,
            keep_log=cfg.keep_log,
        ),
    }

    log_path = state_dir / "prepare.log"
    with pipeline_log(log_path):
        for step_name in STEP_ORDER:
            if step_name not in cfg.steps:
                continue
            if state.is_complete(step_name):
                log.info(f"[{step_name}] already done — skipping")
                continue
            log.info(f"[{step_name}] starting ...")
            try:
                steps[step_name]()
            except Exception as e:
                log.error(f"[{step_name}] FAILED: {e}")
                state.save(state_path)
                raise
            state.mark_complete(step_name)
            state.save(state_path)
            log.info(f"[{step_name}] done")

    if photos_only:
        # The photos-only download holds only the GT cameras' images: never let a later full run reuse it.
        state.completed_steps = [s for s in state.completed_steps if s != "download"]
        state.save(state_path)
        subject_raw = raw_data_dir / subject_id
        if not cfg.keep_raw and subject_raw.exists():
            shutil.rmtree(subject_raw)
            log.info(f"Deleted raw download: {subject_raw}")
        log.info(f"All done. Photos in {gt_dir / 'images' / subject_id}")
        return

    log.info(f"All done. Artefacts in {reconst_dir / 'avatars' / subject_id}")


def main(cfg: PrepareAvatarConfig) -> None:
    cfg.subject_ids = [sid.zfill(3) if sid.isdigit() else sid for sid in cfg.subject_ids]
    if cfg.jobs > 1 and len(cfg.subject_ids) > 1:
        _run_batch(cfg)
    else:
        for subject_id in cfg.subject_ids:
            _run_single(subject_id, cfg)


if __name__ == "__main__":
    # --config YAML is expanded to CLI args; explicit CLI args override it
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre.parse_known_args()

    if pre_args.config is not None:
        with open(pre_args.config) as f:
            yaml_data = yaml.safe_load(f) or {}
        cli_args = _yaml_to_cli_args(yaml_data) + remaining
    else:
        cli_args = remaining

    main(tyro.cli(PrepareAvatarConfig, args=cli_args))
