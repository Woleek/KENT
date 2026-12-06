"""Pipeline step implementations for prepare_avatar."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Optional

from ..config import GAUSSIAN_AVATARS_DIR
from ..rendering.camera import PipelineConfig, render_single_frame  # noqa: E402
from .paths import (
    find_latest_checkpoint,
    seqtag_from_sequences,
    union_dataset_dir,
    vhap_export_dir,
    vhap_output_dir,
)
from .state import PipelineState
from .validation import log, run_subprocess

sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))
from utils.viewer_utils import OrbitCamera  # noqa: E402

from ..rendering.model import load_plain_avatar, reset_flame_params  # noqa: E402

FRONTAL_CAMERA_SERIAL = "222200037"
FRONTAL_CAMERA_IDX = "08"   # index 8 in nersemble_data SERIALS list
GT_N_FRAMES = 22

# Cameras sampled for GT frames: (serial, zero-padded index in nersemble_data SERIALS)
GT_CAMERAS: list[tuple[str, str]] = [
    ("220700191", "06"),   # slight left angle
    ("222200037", "08"),   # frontal
    ("222200047", "10"),   # slight right angle
]


def run_download(
    state: PipelineState,
    n_download_workers: int = 4,
    yes: bool = False,
    cameras: list[str] | None = None,
    assets: list[str] | None = None,
) -> None:
    """Step 1: Download NeRSemble sequences for the subject (all cameras and assets unless restricted)."""
    raw_root = Path(state.raw_data_dir)
    missing = [
        seq for seq in state.sequences
        if not (raw_root / state.subject_id / "sequences" / seq).exists()
    ]
    if not missing:
        log.info("[skip] all sequences already present")
        return
    log.info(f"Downloading {len(missing)} sequence(s): {missing}")
    run_subprocess(
        [
            "nersemble-data", "download", str(raw_root),
            "--participant", state.subject_id,
            "--sequence", ",".join(missing),
            "--assets", *(assets or ["images", "calibration", "color_calibration", "backgrounds"]),
            *(["--camera", ",".join(cameras)] if cameras else []),
            "--n-workers", str(n_download_workers),
        ],
        stdin_input="y\n" if yes else None,
    )


def run_vhap(
    state: PipelineState,
    vhap_root: Optional[Path],
    state_path: Path | None = None,
    landmark_source: str = "star",
    matting_method: str = "background_matting_v2",
    run_eval: bool = True,
    log_media: bool = True,
    resume: bool = True,
    global_epochs: int = 30,
    sequential_steps: int = 50,
) -> None:
    """Step 2: VHAP preprocess, track, export and combine into a union dataset."""
    raw_root = Path(state.raw_data_dir)
    vhap_dir = Path(state.vhap_dir)
    subject_id = state.subject_id

    # --no-project uses the root venv instead of VHAP's own; -m puts cwd on sys.path.
    def vhap_run(args: list[str], **kwargs) -> None:
        run_subprocess(
            ["uv", "run", "--no-project", "python", "-m"] + args, **kwargs
        )

    for seq in state.sequences:
        if seq in state.completed_vhap_sequences:
            log.info(f"[skip] VHAP already done for {seq}")
            continue

        out_dir = vhap_output_dir(vhap_dir, subject_id, seq)
        exp_dir = vhap_export_dir(vhap_dir, subject_id, seq)

        log.info(f"VHAP preprocess: {seq}")
        vhap_run(
            [
                "vhap.preprocess_video",
                "--input", str(raw_root / subject_id / "sequences" / seq),
                "--downsample_scales", "2", "4",
                "--matting_method", matting_method,
            ],
            cwd=vhap_root,
        )

        log.info(f"VHAP track: {seq}")
        track_args = [
            "vhap.track_nersemble_v2",
            "--data.root_folder", str(raw_root),
            "--data.subject", subject_id,
            "--data.sequence", seq,
            "--exp.output_folder", str(out_dir),
            "--data.n_downsample_rgb", "4",
            "--data.landmark_source", landmark_source,
        ]
        if not run_eval:
            track_args += ["--exp.no-run-eval"]
        if not log_media:
            track_args += ["--exp.no-log-media"]
        if not resume:
            track_args += ["--exp.no-resume"]
        if global_epochs != 30:
            track_args += ["--pipeline.rgb_global_tracking.num_epochs", str(global_epochs)]
        if sequential_steps != 50:
            track_args += ["--pipeline.rgb_sequential_tracking.num_steps", str(sequential_steps)]
        vhap_run(track_args, cwd=vhap_root)

        log.info(f"VHAP export: {seq}")
        vhap_run(
            [
                "vhap.export_as_nerf_dataset",
                "--src_folder", str(out_dir),
                "--tgt_folder", str(exp_dir),
                "--background-color", "white",
            ],
            cwd=vhap_root,
        )

        state.mark_vhap_sequence_complete(seq)
        if state_path is not None:
            state.save(state_path)

    log.info("VHAP combine into union dataset ...")
    seqtag = seqtag_from_sequences(state.sequences)
    # Combine uses all sequences, including those finished in an earlier run.
    src_folders = [
        str(vhap_export_dir(vhap_dir, subject_id, seq)) for seq in state.sequences
    ]
    tgt_folder = union_dataset_dir(vhap_dir, subject_id, seqtag)
    vhap_run(
        [
            "vhap.combine_nerf_datasets",
            "--src_folders", *src_folders,
            "--tgt_folder", str(tgt_folder),
        ],
        cwd=vhap_root,
    )


def run_train(
    state: PipelineState,
    reconst_dir: Path,
    train_iterations: int = 30000,
) -> None:
    """Step 3: Train GaussianAvatars and copy artefacts to NeRSembleReconst."""
    vhap_dir = Path(state.vhap_dir)
    train_out = Path(state.train_output_dir)
    subject_id = state.subject_id
    seqtag = seqtag_from_sequences(state.sequences)
    union_dir = union_dataset_dir(vhap_dir, subject_id, seqtag)

    log.info("Training GaussianAvatars (this will take hours) ...")
    run_subprocess(
        [
            sys.executable, "train.py",
            "-s", str(union_dir),
            "-m", str(train_out),
            "--eval",
            "--bind_to_mesh",
            "--white_background",
            "--iterations", str(train_iterations),
            "--save_iterations", str(train_iterations),
        ],
        cwd=GAUSSIAN_AVATARS_DIR,
    )

    log.info("Copying artefacts to NeRSembleReconst ...")
    ckpt_dir = find_latest_checkpoint(train_out)
    avatar_out = reconst_dir / "avatars" / subject_id
    avatar_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_dir / "point_cloud.ply", avatar_out / "point_cloud.ply")
    shutil.copy2(ckpt_dir / "flame_param.npz", avatar_out / "flame_param.npz")
    log.info(f"Saved point_cloud.ply and flame_param.npz to {avatar_out}")


def run_render(subject_id: str, reconst_dir: Path) -> None:
    """Step 4: Render the neutral-pose frontal image to `<reconst_dir>/renders/<id>.png`."""
    import numpy as np
    import torch
    from PIL import Image

    point_path = reconst_dir / "avatars" / subject_id / "point_cloud.ply"
    out_path = reconst_dir / "renders" / f"{subject_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading model from {point_path} ...")
    gaussians = load_plain_avatar(point_path)
    reset_flame_params(gaussians)

    pipeline = PipelineConfig(background_color=[1.0, 1.0, 1.0])
    root_cam = OrbitCamera(960, 540, r=1, fovy=20, convention="opencv")

    log.info("Rendering neutral-pose frontal frame ...")
    with torch.no_grad():
        rendered = render_single_frame(gaussians, root_cam, pipeline)  # (H, W, C) in [0,1]

    img_np = (rendered.cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(str(out_path))
    log.info(f"Saved reference render to {out_path}")


VIDEO_FPS_TARGET = 25  # vhap.preprocess_video default


def extract_gt_camera_frames(state: PipelineState) -> None:
    """Extract full-resolution frames of the GT cameras from the downloaded videos.

    Used when VHAP did not run (photos-only). Frames are written exactly as ``vhap.preprocess_video``
    writes them: ``<seq>/images/cam_<serial>_%06d.jpg`` at 25 fps, quality 1.
    """
    raw_root = Path(state.raw_data_dir)
    for seq in state.sequences:
        images_dir = raw_root / state.subject_id / "sequences" / seq / "images"
        for serial, _ in GT_CAMERAS:
            video = images_dir / f"cam_{serial}.mp4"
            if not video.exists() or any(images_dir.glob(f"cam_{serial}_*.jpg")):
                continue
            log.info(f"Extracting frames: {video}")
            run_subprocess([
                "ffmpeg", "-v", "error", "-i", str(video),
                "-vf", f"fps={VIDEO_FPS_TARGET},scale=iw:ih",
                "-start_number", "0", "-qscale:v", "1",
                str(images_dir / f"cam_{serial}_%06d.jpg"),
            ])


def run_gt(state: PipelineState, gt_dir: Path) -> None:
    """Step 5: Sample GT frames from GT_CAMERAS into `<gt_dir>/images/<id>/`."""
    import numpy as np

    raw_root = Path(state.raw_data_dir)
    subject_id = state.subject_id

    out_dir = gt_dir / "images" / subject_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect frames per camera.
    camera_frames: list[tuple[str, str, list[Path]]] = []
    for serial, cam_idx in GT_CAMERAS:
        all_frames: list[Path] = []
        for seq in state.sequences:
            images_dir = raw_root / subject_id / "sequences" / seq / "images"
            if images_dir.exists():
                all_frames.extend(sorted(images_dir.glob(f"cam_{serial}_*.jpg")))

        if not all_frames:
            log.warning(
                f"No frames found for camera {serial} (idx {cam_idx}), skipping. "
                f"Expected cam_{serial}_*.jpg under "
                f"{raw_root / subject_id / 'sequences' / '<seq>' / 'images'}."
            )
            continue
        camera_frames.append((serial, cam_idx, all_frames))

    if not camera_frames:
        raise RuntimeError(
            f"No GT frames found for subject {subject_id}. "
            "Ensure VHAP preprocess_video.py has run."
        )

    # Split GT_N_FRAMES evenly across cameras; remainder goes to the first ones.
    n_cams = len(camera_frames)
    base, remainder = divmod(GT_N_FRAMES, n_cams)
    per_cam = [base + (1 if i < remainder else 0) for i in range(n_cams)]

    total_saved = 0
    for (serial, cam_idx, all_frames), n in zip(camera_frames, per_cam):
        n = min(n, len(all_frames))
        indices = np.round(np.linspace(0, len(all_frames) - 1, n)).astype(int)
        for sample_idx, frame_path in enumerate([all_frames[i] for i in indices]):
            frame_stem = frame_path.stem
            out_name = f"{sample_idx}_{frame_stem}_{cam_idx}.png"
            shutil.copy2(frame_path, out_dir / out_name)
        total_saved += n
        log.info(f"Saved {n} GT frames for camera {cam_idx} ({serial})")

    log.info(f"Saved {total_saved} GT frames total to {out_dir}")


def run_cleanup(
    state: PipelineState,
    reconst_dir: Path,
    keep_raw: bool = False,
    keep_vhap: bool = False,
    keep_log: bool = False,
) -> None:
    """Step 6: Delete intermediate data to free disk space."""
    subject_id = state.subject_id
    raw_root = Path(state.raw_data_dir)
    vhap_dir = Path(state.vhap_dir)
    train_out = Path(state.train_output_dir)

    # Only delete training output once the artefacts have been copied.
    ply_dest = reconst_dir / "avatars" / subject_id / "point_cloud.ply"
    if not ply_dest.exists():
        raise RuntimeError(
            f"Refusing to delete training output: "
            f"point_cloud.ply not found at {ply_dest}. "
            "Run or re-run the 'train' step first."
        )

    if not keep_raw:
        subject_raw = raw_root / subject_id
        if subject_raw.exists():
            shutil.rmtree(subject_raw)
            log.info(f"Deleted raw download: {subject_raw}")

    if not keep_vhap:
        for pattern in [
            f"output/nersemble/{subject_id}_*",
            f"export/nersemble/{subject_id}_*",
            f"export/nersemble/UNION10_{subject_id}_*",
        ]:
            for d in vhap_dir.glob(pattern):
                shutil.rmtree(d)
                log.info(f"Deleted VHAP dir: {d}")

    if train_out.exists():
        shutil.rmtree(train_out)
        log.info(f"Deleted training output: {train_out}")

    if not keep_log:
        log_path = reconst_dir / "avatars" / subject_id / "prepare.log"
        if log_path.exists():
            log_path.unlink()
            log.info(f"Deleted pipeline log: {log_path}")
        print(f"  Deleted pipeline log: {log_path}")
