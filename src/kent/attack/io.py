"""Output management and PLY I/O for adversarial attack results."""

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import torch
from plyfile import PlyData


def normalize_camera_angles(
    angle_values: Optional[list[float]],
) -> list[tuple[float, float, float, float, float, float]]:
    """Validate 6 orbit bounds (x/y/z min, max) and return them as a one-element list of float tuples."""
    if not angle_values:
        return [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

    if len(angle_values) != 6:
        raise ValueError(
            "camera_boundary_angles must contain exactly 6 float values: "
            "orbit_x_min orbit_x_max orbit_y_min orbit_y_max orbit_z_min orbit_z_max"
        )

    orbit_x_min, orbit_x_max, orbit_y_min, orbit_y_max, orbit_z_min, orbit_z_max = angle_values
    return [(
        float(orbit_x_min),
        float(orbit_x_max),
        float(orbit_y_min),
        float(orbit_y_max),
        float(orbit_z_min),
        float(orbit_z_max),
    )]


def ensure_output_structure(
    output_dir: Path, epsilons: list[float], avatar_id: str
) -> None:
    """Create `eps_<value>/{renders,avatars/<avatar_id>}` under `output_dir` for each epsilon."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for eps in epsilons:
        eps_dir = output_path / f"eps_{eps:.3f}"
        eps_dir.mkdir(parents=True, exist_ok=True)
        (eps_dir / "renders").mkdir(parents=True, exist_ok=True)
        (eps_dir / "avatars" / avatar_id).mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append a single JSON object as one line to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    """Return the SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_ply_with_accessory_features(
    original_ply_path: Path,
    new_accessory_features: torch.Tensor,
    accessory_mask: torch.Tensor,
    output_ply_path: Path,
    features_type: str = "DC",
) -> None:
    """Write a PLY with new SH features for the accessory gaussians only.

    `new_accessory_features` has shape (N_acc, 1|15|16, 3) for `features_type` DC|AC|DCAC.
    """
    try:
        plydata = PlyData.read(original_ply_path)
    except Exception as e:
        print(f"Error reading PLY file {original_ply_path}: {e}")
        return

    if "vertex" not in plydata:
        raise ValueError("PLY file does not contain a 'vertex' element")

    vertices = plydata["vertex"].data
    prop_names = vertices.dtype.names

    if isinstance(new_accessory_features, torch.Tensor):
        new_accessory_features = new_accessory_features.detach().cpu().numpy()
    if isinstance(accessory_mask, torch.Tensor):
        accessory_mask = accessory_mask.detach().cpu().numpy()

    accessory_indices = accessory_mask.nonzero()[0]

    # Split DCAC into DC and AC parts
    if features_type == "DCAC":
        dc_features = new_accessory_features[:, :1, :]
        ac_features = new_accessory_features[:, 1:, :]
    elif features_type == "DC":
        dc_features = new_accessory_features
        ac_features = None
    else:
        dc_features = None
        ac_features = new_accessory_features

    if dc_features is not None:
        dc_props = ["f_dc_0", "f_dc_1", "f_dc_2"]
        if not all(p in prop_names for p in dc_props):
            raise ValueError(f"PLY missing DC properties: {dc_props}")
        dc_np = dc_features.squeeze()
        if dc_np.ndim == 3:
            dc_np = dc_np.reshape(-1, 3)
        assert dc_np.shape[0] == len(accessory_indices)
        for c, prop in enumerate(dc_props):
            vertices[prop][accessory_indices] = dc_np[:, c].astype(vertices[prop].dtype)

    # Mapping: f_rest_{i} = tensor[:, i % n_rest, i // n_rest]
    # where n_rest = (max_sh_degree + 1)^2 - 1 = 15 for SH degree 3
    if ac_features is not None:
        n_rest = ac_features.shape[1]  # 15 for SH degree 3
        n_ac_props = n_rest * 3
        ac_prop_names = [f"f_rest_{i}" for i in range(n_ac_props)]
        if not all(p in prop_names for p in ac_prop_names):
            raise ValueError(f"PLY missing AC properties (expected {n_ac_props} f_rest_* fields)")
        assert ac_features.shape[0] == len(accessory_indices)
        for i in range(n_ac_props):
            k, c = i % n_rest, i // n_rest
            vertices[f"f_rest_{i}"][accessory_indices] = ac_features[:, k, c].astype(
                vertices[f"f_rest_{i}"].dtype
            )

    output_dir = output_ply_path.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    plydata.write(output_ply_path)


def write_ply_with_accessory_positions(
    original_ply_path: Path,
    new_positions: torch.Tensor,
    accessory_mask: torch.Tensor,
    output_ply_path: Path,
) -> None:
    """Write a PLY with new local-space xyz (N_acc, 3) for the accessory gaussians only."""
    plydata = PlyData.read(str(original_ply_path))
    vertices = plydata["vertex"].data

    if isinstance(new_positions, torch.Tensor):
        new_positions = new_positions.detach().cpu().numpy()
    if isinstance(accessory_mask, torch.Tensor):
        accessory_mask = accessory_mask.detach().cpu().numpy()

    accessory_indices = accessory_mask.nonzero()[0]
    assert new_positions.shape[0] == len(accessory_indices)

    for c, prop in enumerate(["x", "y", "z"]):
        vertices[prop][accessory_indices] = new_positions[:, c].astype(vertices[prop].dtype)

    output_ply_path.parent.mkdir(parents=True, exist_ok=True)
    plydata.write(str(output_ply_path))


def write_ply_with_clip_modifications(
    original_ply_path: Path,
    output_ply_path: Path,
    accessory_mask: torch.Tensor,
    features_type: str = "DCAC",
    new_features: torch.Tensor | None = None,
    new_positions: torch.Tensor | None = None,
    new_opacity: torch.Tensor | None = None,
    new_scaling: torch.Tensor | None = None,
    new_rotation: torch.Tensor | None = None,
) -> None:
    """Write a PLY with any of the given accessory attributes replaced, in a single read/write.

    Each `new_*` argument covers the N_acc accessory gaussians (features: (N_acc, 1|15|16, 3)
    for `features_type` DC|AC|DCAC); None leaves that attribute unchanged.
    """
    plydata = PlyData.read(str(original_ply_path))
    vertices = plydata["vertex"].data
    prop_names = vertices.dtype.names

    if isinstance(accessory_mask, torch.Tensor):
        accessory_mask = accessory_mask.detach().cpu().numpy()
    accessory_indices = accessory_mask.nonzero()[0]

    if new_features is not None:
        if isinstance(new_features, torch.Tensor):
            new_features = new_features.detach().cpu().numpy()
        assert new_features.shape[0] == len(accessory_indices)

        features_type = features_type.upper()
        if features_type not in {"DC", "AC", "DCAC"}:
            raise ValueError(
                f"Unsupported features_type for KENT output: {features_type}"
            )

        if features_type in {"DC", "DCAC"}:
            dc_features = new_features if features_type == "DC" else new_features[:, :1, :]
            dc_np = dc_features.squeeze()
            if dc_np.ndim == 3:
                dc_np = dc_np.reshape(-1, 3)
            for c, prop in enumerate(["f_dc_0", "f_dc_1", "f_dc_2"]):
                vertices[prop][accessory_indices] = dc_np[:, c].astype(vertices[prop].dtype)

        if features_type in {"AC", "DCAC"}:
            ac_features = new_features if features_type == "AC" else new_features[:, 1:, :]
            n_rest = ac_features.shape[1]
            n_ac_props = n_rest * 3
            for i in range(n_ac_props):
                k, c = i % n_rest, i // n_rest
                vertices[f"f_rest_{i}"][accessory_indices] = ac_features[:, k, c].astype(
                    vertices[f"f_rest_{i}"].dtype
                )

    if new_positions is not None:
        if isinstance(new_positions, torch.Tensor):
            new_positions = new_positions.detach().cpu().numpy()
        assert new_positions.shape[0] == len(accessory_indices)
        for c, prop in enumerate(["x", "y", "z"]):
            vertices[prop][accessory_indices] = new_positions[:, c].astype(vertices[prop].dtype)

    if new_opacity is not None and "opacity" in prop_names:
        if isinstance(new_opacity, torch.Tensor):
            new_opacity = new_opacity.detach().cpu().numpy()
        new_opacity = new_opacity.reshape(-1)
        assert new_opacity.shape[0] == len(accessory_indices)
        vertices["opacity"][accessory_indices] = new_opacity.astype(vertices["opacity"].dtype)

    if new_scaling is not None:
        if isinstance(new_scaling, torch.Tensor):
            new_scaling = new_scaling.detach().cpu().numpy()
        assert new_scaling.shape[0] == len(accessory_indices)
        for i, prop in enumerate(["scale_0", "scale_1", "scale_2"]):
            if prop in prop_names:
                vertices[prop][accessory_indices] = new_scaling[:, i].astype(vertices[prop].dtype)

    if new_rotation is not None:
        if isinstance(new_rotation, torch.Tensor):
            new_rotation = new_rotation.detach().cpu().numpy()
        assert new_rotation.shape[0] == len(accessory_indices)
        for i, prop in enumerate(["rot_0", "rot_1", "rot_2", "rot_3"]):
            if prop in prop_names:
                vertices[prop][accessory_indices] = new_rotation[:, i].astype(vertices[prop].dtype)

    output_ply_path.parent.mkdir(parents=True, exist_ok=True)
    plydata.write(str(output_ply_path))


def ensure_clip_output_structure(
    output_dir: Path, avatar_id: str
) -> None:
    """Create `renders/` and `avatars/<avatar_id>/` under `output_dir`."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "renders").mkdir(parents=True, exist_ok=True)
    (output_path / "avatars" / avatar_id).mkdir(parents=True, exist_ok=True)