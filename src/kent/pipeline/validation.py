"""Startup validation and subprocess helper."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator

from .paths import seqtag_from_sequences, union_dataset_dir

log = logging.getLogger("kent.pipeline")

# File handle that subprocess output is tee'd to; set by pipeline_log().
_active_log: IO[str] | None = None


@contextmanager
def pipeline_log(path: Path) -> Iterator[None]:
    """Configure logging to *path* and tee subprocess output there while active."""
    global _active_log

    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S"
    ))

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))

    log.setLevel(logging.DEBUG)
    log.addHandler(fh)
    log.addHandler(sh)
    log.propagate = False

    with open(path, "a", encoding="utf-8") as raw_fh:
        _active_log = raw_fh
        try:
            yield
        finally:
            _active_log = None
            log.removeHandler(fh)
            log.removeHandler(sh)
            fh.close()


def run_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    isolate_venv: bool = False,
    stdin_input: str | None = None,
    env_override: dict[str, str] | None = None,
) -> None:
    """Run a subprocess, raising RuntimeError on non-zero exit.

    Args:
        cmd: Command and arguments.
        cwd: Working directory for the subprocess.
        isolate_venv: If True, strip VIRTUAL_ENV and PYTHONPATH from the
            subprocess environment so the parent uv venv does not interfere
            with the subprocess's own environment.
        stdin_input: If provided, pipe this string to the subprocess's stdin
            (e.g. "y\\n" to auto-accept interactive prompts).
        env_override: If provided, use this dict as the full subprocess
            environment instead of inheriting from os.environ.
    """
    if env_override is not None:
        env = env_override
    elif isolate_venv:
        env = {
            k: v for k, v in os.environ.items()
            if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")
        }
    else:
        env = None

    if _active_log is not None:
        # Tee stdout+stderr to the terminal and the log.
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE if stdin_input else None,
        )
        if stdin_input:
            assert proc.stdin is not None
            proc.stdin.write(stdin_input)
            proc.stdin.close()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            _active_log.write(line)
            _active_log.flush()
        proc.wait()
        returncode = proc.returncode
    else:
        result = subprocess.run(
            cmd, cwd=cwd, env=env, text=True, capture_output=False,
            input=stdin_input,
        )
        returncode = result.returncode

    if returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {returncode}): {' '.join(str(c) for c in cmd)}"
        )


def validate_preconditions(
    subject_id: str,
    sequences: list[str],
    vhap_dir: Path,
    skip_vhap: bool,
    vhap_root: Path | None,
    flame_assets_path: Path,
    check_vhap: bool = True,
) -> None:
    """Check all preconditions before running any pipeline step.

    ``check_vhap=False`` skips the VHAP and FLAME checks (photos-only runs).

    Raises RuntimeError listing all failures if any checks fail.
    """
    errors: list[str] = []

    if shutil.which("nersemble-data") is None:
        errors.append(
            "'nersemble-data' CLI not found on PATH. "
            "Install via: pip install nersemble_data"
        )

    if not check_vhap:
        pass
    elif not skip_vhap:
        if vhap_root is None:
            errors.append(
                "--vhap-root must be set (or VHAP_ROOT env var) when VHAP is enabled"
            )
        elif not vhap_root.exists():
            errors.append(f"VHAP root directory does not exist: {vhap_root}")
        else:
            if shutil.which("uv") is None:
                errors.append(
                    "'uv' not found on PATH. "
                    "Install via: curl -LsSf https://astral.sh/uv/install.sh | sh"
                )
    else:
        seqtag = seqtag_from_sequences(sequences)
        union = union_dataset_dir(vhap_dir, subject_id, seqtag)
        if not union.exists():
            errors.append(
                f"--skip-vhap is set but union dataset not found at: {union}"
            )

    if check_vhap and not flame_assets_path.exists():
        errors.append(f"FLAME assets not found at: {flame_assets_path}")

    if errors:
        msg = "Startup validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(msg)
