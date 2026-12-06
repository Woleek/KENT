#!/usr/bin/env python
"""Inspect and validate registered face recognition models."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from kent.models import get_model_spec, get_model_specs, list_verification_models
from kent.models.base import compute_file_sha256

console = Console()


def find_asset_path(paths: tuple[Path, ...]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def cmd_list() -> int:
    models = list_verification_models()
    if not models:
        console.print("[yellow]No face recognition models are registered.[/yellow]")
        return 1

    for model_name, variants in models.items():
        specs = get_model_specs(model_name)

        table = Table(
            title=f"[bold]{model_name}[/bold]",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
            title_style="bold magenta",
        )
        table.add_column("Variant", style="bold")
        table.add_column("Display Name")
        table.add_column("Emb Dim", justify="right")
        table.add_column("Input Size", justify="right")
        table.add_column("Threshold", justify="right")
        table.add_column("Detector")
        table.add_column("Requirements")
        table.add_column("Notes")

        for variant in variants:
            spec = specs[variant]
            threshold = "n/a" if spec.threshold is None else f"{spec.threshold:.4f}"
            detector = spec.detector or "none"
            requirements = ", ".join(spec.requirements) if spec.requirements else ""
            notes = spec.notes[0] if spec.notes else ""
            table.add_row(
                spec.model_id,
                spec.display_name,
                str(spec.embedding_dim),
                f"{spec.input_size[0]}x{spec.input_size[1]}",
                threshold,
                detector,
                requirements,
                notes,
            )

        console.print(table)
        console.print()

    return 0


def cmd_validate(model_name: str | None, variant: str | None, check_hashes: bool) -> int:
    specs: list = []
    if model_name is None:
        for name, variants in list_verification_models().items():
            for current_variant in variants:
                specs.append(get_model_spec(name, current_variant))
    else:
        if variant is None:
            for current_variant in get_model_specs(model_name):
                specs.append(get_model_spec(model_name, current_variant))
        else:
            specs.append(get_model_spec(model_name, variant))

    exit_code = 0
    for spec in specs:
        table = Table(
            title=f"[bold]{spec.model_id}[/bold]",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
            title_style="bold magenta",
            expand=True,
        )
        table.add_column("Asset", style="bold", no_wrap=True, min_width=12)
        table.add_column("Status", justify="center", no_wrap=True, min_width=10)
        table.add_column("Path", overflow="fold", ratio=1)
        table.add_column("Note", overflow="fold", ratio=1)

        guidance: list[tuple[str, str, list[str]]] = []

        for asset in spec.assets:
            candidate_paths = asset.candidate_paths()
            path = find_asset_path(candidate_paths)
            status = "OK" if path is not None else "MISSING"
            note = ""

            if check_hashes and asset.sha256 is not None and path is not None:
                digest = compute_file_sha256(path)
                if digest == asset.sha256:
                    note = "[green]sha256 ✓[/green]"
                else:
                    note = f"[red]sha256 mismatch[/red]\n  expected: {asset.sha256}\n  got:      {digest}"
                    status = "INVALID"
            elif asset.auto_download and path is None:
                note = "[dim]auto-download available[/dim]"

            status_styled = {
                "OK": "[bold green]✓ OK[/bold green]",
                "MISSING": "[bold red]✗ MISSING[/bold red]",
                "INVALID": "[bold red]✗ INVALID[/bold red]",
            }.get(status, status)

            resolved_path = str(path) if path is not None else "[dim](not found)[/dim]"
            table.add_row(asset.key, status_styled, resolved_path, note)

            if status != "OK":
                exit_code = 1
                hints: list[str] = []
                if len(candidate_paths) > 1:
                    hints.append("Accepted locations:\n" + "\n".join(f"  {p}" for p in candidate_paths))
                elif candidate_paths:
                    hints.append(f"Expected at: {candidate_paths[0]}")
                if asset.source_url:
                    hints.append(f"Source:  {asset.source_url}")
                if asset.install_hint:
                    hints.append(f"Hint:    {asset.install_hint}")
                if hints:
                    guidance.append((asset.key, status, hints))

        console.print(table)

        for key, status, hints in guidance:
            console.print(f"  [bold red]{key}[/bold red]")
            for hint in hints:
                for line in hint.splitlines():
                    console.print(f"  [dim]{line}[/dim]")
        if guidance:
            console.print()
        else:
            console.print()

    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List registered FR models and variants")

    validate = subparsers.add_parser("validate", help="Validate installed model assets")
    validate.add_argument("--model", type=str, default=None, help="Model name to validate")
    validate.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Optional variant to validate (requires --model)",
    )
    validate.add_argument(
        "--check-hashes",
        action="store_true",
        help="Validate SHA256 hashes for assets that declare them",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        return cmd_list()
    if args.command == "validate":
        if args.variant is not None and args.model is None:
            parser.error("--variant requires --model")
        return cmd_validate(args.model, args.variant, args.check_hashes)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
