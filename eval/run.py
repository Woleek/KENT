"""Orchestrator: produce masked artifacts with a registered method, and score them under LOO.

Scoring is path-driven through :mod:`eval.layout`, so externally produced
``frontal.png`` files score without any method code. ``1to1`` always runs, ``rank_k``
when selected, and ``vrl`` only for VRL-capable methods.

    uv run python -m eval.run --method kent --mode produce
    uv run python -m eval.run --method kent --mode score --metrics 1to1 rank_k vrl
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .metrics.metrics import MetricInput, MetricResult, get_metric
from .layout import LOOFold, loo_folds, masked_path, subjects as all_subjects, table_path

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


@dataclass(frozen=True)
class ProducedArtifacts:
    """Outputs of :meth:`Method.produce` for one ``(subject, fold)``.

    ``frontal`` is required; ``views`` (K x K grid) and ``ply`` are optional.
    """

    frontal: Path
    views: tuple[Path, ...] = ()
    ply: Path | None = None


@runtime_checkable
class Method(Protocol):
    """A masking-method plugin.

    ``name`` is the method key in output paths, ``env`` the isolated environment it
    runs in (``"core"`` for in-process), and ``vrl_capable`` gates the VRL metric.
    An optional ``produce_batch(subjects, fold)`` runs a whole fold in one process
    and returns one :class:`ProducedArtifacts` (or ``None`` on failure) per subject.
    """

    name: str
    env: str
    vrl_capable: bool

    def produce(self, subject: str, fold: LOOFold) -> ProducedArtifacts:
        """Mask ``subject`` against ``fold.train``; write canonical artifacts."""
        ...



_METHOD_REGISTRY: dict[str, Method] = {}


def register_method(method: Method) -> Method:
    """Register a method plugin under its ``name``. Raises on a duplicate."""
    if method.name in _METHOD_REGISTRY:
        raise ValueError(f"Method '{method.name}' is already registered.")
    _METHOD_REGISTRY[method.name] = method
    return method


def get_method(name: str) -> Method:
    """Return the registered :class:`Method` named ``name``."""
    try:
        return _METHOD_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(sorted(_METHOD_REGISTRY)) or "<none>"
        raise KeyError(
            f"Unknown method '{name}'. Registered methods: {available}."
        ) from error


def list_methods() -> list[str]:
    """Return the registered method names, sorted."""
    return sorted(_METHOD_REGISTRY)


def _resolve_folds(names: Sequence[str] | None) -> list[LOOFold]:
    """Resolve fold names (held-out surrogate names) to :class:`LOOFold`s."""
    folds = list(loo_folds())
    if not names:
        return folds
    by_name = {fold.name: fold for fold in folds}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(
            f"Unknown fold(s) {missing}. Valid folds (held-out surrogates): "
            f"{sorted(by_name)}."
        )
    return [by_name[n] for n in names]


def _resolve_subjects(names: Sequence[str] | None) -> list[str]:
    """Resolve the subject pool (default: every subject with a bare avatar PLY)."""
    if names:
        return list(names)
    return all_subjects()


def _is_vrl_capable(method_name: str, cli_flag: bool) -> bool:
    """Whether VRL applies: a registered method's own flag, else the CLI flag."""
    method = _METHOD_REGISTRY.get(method_name)
    if method is not None:
        return bool(method.vrl_capable)
    return cli_flag


def _select_metrics(requested: Sequence[str], method_name: str, vrl_capable: bool) -> list[str]:
    """Order the metric set with ``1to1`` first; drop ``vrl`` for non-VRL-capable methods."""
    selected: list[str] = ["1to1"]
    for name in requested:
        if name not in selected:
            selected.append(name)

    if "vrl" in selected and not vrl_capable:
        print(
            f"[run] skipping 'vrl' for method '{method_name}': not VRL-capable "
            "(pixel-space mask; no viewpoint sweep)."
        )
        selected = [m for m in selected if m != "vrl"]
    return selected


_KEY_COLUMNS = ("method", "fold", "subject")
_SUMMARY_KEY_COLUMNS = ("method", "fold")


def _format_value(value: float) -> str:
    return repr(float(value))


def _rows_from_result(result: MetricResult, has_reducer: bool) -> list[dict[str, str]]:
    """Flatten a :class:`MetricResult` into per-subject rows.

    Metrics with a reducer get their fold aggregate in ``<metric>_summary.tsv``;
    others keep an inline ``__aggregate__`` row.
    """
    rows: list[dict[str, str]] = []
    for subject, fields in result.per_subject.items():
        row = {"method": result.method, "fold": result.fold, "subject": subject}
        row.update({k: _format_value(v) for k, v in fields.items()})
        rows.append(row)
    if not has_reducer and result.aggregate:
        row = {"method": result.method, "fold": result.fold, "subject": "__aggregate__"}
        row.update({k: _format_value(v) for k, v in result.aggregate.items()})
        rows.append(row)
    return rows


def _read_table(path: Path) -> tuple[list[str], dict[tuple[str, str, str], dict[str, str]]]:
    """Read an existing metric TSV into ``(columns, {key: row})`` (empty if absent)."""
    if not path.exists():
        return list(_KEY_COLUMNS), {}
    lines = path.read_text().splitlines()
    if not lines:
        return list(_KEY_COLUMNS), {}
    columns = lines[0].split("\t")
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for line in lines[1:]:
        if not line:
            continue
        values = line.split("\t")
        row = {col: (values[i] if i < len(values) else "") for i, col in enumerate(columns)}
        key = (row.get("method", ""), row.get("fold", ""), row.get("subject", ""))
        rows[key] = row
    return columns, rows


def write_metric_table(result: MetricResult) -> Path:
    """Merge a metric result into ``results/tables/<metric>.tsv`` (keyed by method, fold, subject) and return the path."""
    path = table_path(result.metric, create_parents=True)
    has_reducer = get_metric(result.metric).aggregate is not None
    _, rows = _read_table(path)
    # Aggregate rows of reducer-backed metrics live in the summary table instead.
    if has_reducer:
        rows = {key: row for key, row in rows.items() if key[2] != "__aggregate__"}

    for row in _rows_from_result(result, has_reducer):
        key = (row["method"], row["fold"], row["subject"])
        rows[key] = row

    # Key columns first, then data columns that have a non-empty value in some row.
    columns: list[str] = list(_KEY_COLUMNS)
    for key in sorted(rows):
        for col, value in rows[key].items():
            if col in _KEY_COLUMNS or value == "":
                continue
            if col not in columns:
                columns.append(col)

    ordered_keys = sorted(rows)
    with path.open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        for key in ordered_keys:
            row = rows[key]
            handle.write("\t".join(row.get(col, "") for col in columns) + "\n")

    _write_summary_table(result.metric)
    return path


def _write_summary_table(metric_name: str) -> "Path | None":
    """Rewrite ``results/tables/<metric>_summary.tsv`` by reducing per-subject rows per (method, fold).

    Returns the path, or ``None`` for metrics without a reducer.
    """
    spec = get_metric(metric_name)
    if spec.aggregate is None:
        return None

    columns, rows = _read_table(table_path(metric_name))
    data_cols = [c for c in columns if c not in _KEY_COLUMNS]

    groups: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for (method, fold, subject), row in rows.items():
        if subject == "__aggregate__":
            continue
        fields: dict[str, float] = {}
        for col in data_cols:
            value = row.get(col, "")
            if value != "":
                fields[col] = float(value)
        groups.setdefault((method, fold), {})[subject] = fields

    summary_columns: list[str] = list(_SUMMARY_KEY_COLUMNS)
    summary_rows: dict[tuple[str, str], dict[str, str]] = {}
    for (method, fold), per_subject in sorted(groups.items()):
        agg = spec.aggregate(per_subject)
        srow = {"method": method, "fold": fold}
        srow.update({k: _format_value(v) for k, v in agg.items()})
        for col in srow:
            if col not in summary_columns:
                summary_columns.append(col)
        summary_rows[(method, fold)] = srow

    summary_path = table_path(f"{metric_name}_summary", create_parents=True)
    with summary_path.open("w") as handle:
        handle.write("\t".join(summary_columns) + "\n")
        for key in sorted(summary_rows):
            srow = summary_rows[key]
            handle.write("\t".join(srow.get(col, "") for col in summary_columns) + "\n")
    return summary_path


def score(
    method: str,
    metrics: Sequence[str],
    subjects: Sequence[str],
    folds: Sequence[LOOFold],
    device: "torch.device",
    vrl_capable: bool,
) -> dict[str, list[MetricResult]]:
    """Score produced masked artifacts under LOO and write the metric tables.

    Returns ``{metric: [per-fold results]}``.
    """
    from . import fr

    selected = _select_metrics(metrics, method, vrl_capable)
    results: dict[str, list[MetricResult]] = {name: [] for name in selected}

    for fold in folds:
        embedder = fr.load_surrogate(fold.held_out, device)
        for metric_name in selected:
            spec = get_metric(metric_name)
            inp = MetricInput(
                method=method,
                fold=fold.name,
                embedder=embedder,
                subjects=list(subjects),
                device=device,
            )
            result = spec.fn(inp)
            write_metric_table(result)
            results[metric_name].append(result)
            agg = result.aggregate
            print(
                f"[score] {metric_name:8s} method={method} fold={fold.name} "
                + " ".join(f"{k}={v}" for k, v in agg.items())
            )
    return results


def produce(
    method_name: str,
    subjects: Sequence[str],
    folds: Sequence[LOOFold],
) -> list[ProducedArtifacts]:
    """Run a registered method over ``folds x subjects`` and check each frontal exists."""
    method = get_method(method_name)
    batch_fn = getattr(method, "produce_batch", None)
    produced: list[ProducedArtifacts] = []

    def _validate(subject: str, fold: LOOFold, artifacts: ProducedArtifacts) -> None:
        expected = masked_path(method.name, fold.name, subject, "frontal.png")
        if not artifacts.frontal.exists():
            raise FileNotFoundError(
                f"Method '{method.name}' returned a frontal that does not "
                f"exist: {artifacts.frontal} (expected near {expected})."
            )

    failures: list[tuple[str, str]] = []  # (fold, subject) that failed to produce
    for fold in folds:
        if callable(batch_fn):
            # A None entry marks a subject that failed; the rest of the fold continues.
            batch = batch_fn(list(subjects), fold)
            if len(batch) != len(subjects):
                raise ValueError(
                    f"Method '{method.name}'.produce_batch returned {len(batch)} "
                    f"entr(y/ies) for {len(subjects)} subject(s) in fold "
                    f"'{fold.name}' (must be one per subject, None for a failure)."
                )
            for subject, artifacts in zip(subjects, batch):
                if artifacts is None:
                    print(f"[produce] {method.name} fold={fold.name} subject={subject}: "
                          "FAILED — skipped (see driver log above).")
                    failures.append((fold.name, subject))
                    continue
                _validate(subject, fold, artifacts)
                produced.append(artifacts)
        else:
            for subject in subjects:
                artifacts = method.produce(subject, fold)
                _validate(subject, fold, artifacts)
                produced.append(artifacts)

    if failures:
        print(f"[produce] {method_name}: {len(failures)} subject-fold(s) FAILED: "
              + ", ".join(f"{s}/{f}" for f, s in failures))
    return produced


def save_hwc_png(image: "torch.Tensor", path: Path) -> Path:
    """Save an HWC RGB ``[0, 1]`` tensor as a PNG, creating parent directories."""
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = image.detach().cpu().clamp(0.0, 1.0).numpy()
    arr = (arr * 255.0).round().astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(str(path))
    return path


@dataclass
class RunConfig:
    """CLI configuration."""

    method: str = "kent"
    """Registered method (produce) or a results/masked/<method>/ label (score)."""

    mode: str = "score"
    """'score' or 'produce'. Run as separate invocations; there is no combined mode."""

    metrics: list[str] = field(default_factory=lambda: ["1to1", "rank_k"])
    """Metrics to compute; '1to1' is always included, 'vrl' only for VRL-capable methods."""

    subjects: list[str] = field(default_factory=list)
    """Subject IDs to run; empty = every subject with a bare avatar PLY."""

    folds: list[str] = field(default_factory=list)
    """Held-out surrogate names (fold keys); empty = all four LOO folds."""

    vrl_capable: bool = False
    """Mark an unregistered method as VRL-capable."""

    device: str = "cuda"
    """Compute device ('cuda' or 'cpu'); falls back to CPU if CUDA is absent."""



def main(cfg: RunConfig) -> None:
    """Dispatch to produce or score."""
    import torch

    from kent.models import resolve_compute_device

    from . import methods  # noqa: F401  (populates the method registry)

    device = torch.device(resolve_compute_device("cuda" if cfg.device == "cuda" else "cpu"))
    folds = _resolve_folds(cfg.folds)
    subjects = _resolve_subjects(cfg.subjects)
    vrl_capable = _is_vrl_capable(cfg.method, cfg.vrl_capable)

    if cfg.mode not in ("produce", "score"):
        raise ValueError(
            f"mode must be 'produce' or 'score' (got {cfg.mode!r}). Produce and score are "
            "always separate invocations — there is no combined mode."
        )

    if cfg.mode == "produce":
        produced = produce(cfg.method, subjects, folds)
        print(f"[run] produced {len(produced)} masked artifact set(s).")

    if cfg.mode == "score":
        score(cfg.method, cfg.metrics, subjects, folds, device, vrl_capable)


__all__ = [
    "ProducedArtifacts",
    "Method",
    "register_method",
    "get_method",
    "list_methods",
    "write_metric_table",
    "score",
    "produce",
    "save_hwc_png",
    "RunConfig",
    "main",
]


if __name__ == "__main__":
    import tyro

    # Under `python -m`, this file also loads as `eval.run`, where methods register;
    # dispatch through that copy so the registry is populated.
    from eval.run import RunConfig as _RunConfig, main as _main

    _main(tyro.cli(_RunConfig))
