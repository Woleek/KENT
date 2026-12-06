"""Post-process an aligned accessory: resolve FLAME mesh collisions, bind it to the mesh,
prune intersecting avatar Gaussians and write a combined avatar+accessory PLY.

Usage:
    uv run python scripts/optimize_accessory.py \
        --avatar-dir datasets/NeRSembleReconst/avatars/306 \
        --accessory-path aligned_accessories/glasses_aligned.ply \
        --verbose
"""

import sys
from pathlib import Path

from kent.config import GAUSSIAN_AVATARS_DIR

if str(GAUSSIAN_AVATARS_DIR) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))

import shutil
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import tyro
from plyfile import PlyData, PlyElement
from scene.flame_gaussian_model import FlameGaussianModel
from scene.gaussian_model import GaussianModel

from utils.graphics_utils import compute_face_normals, safe_normalize


def knn_points_torch(
    query: torch.Tensor,
    target: torch.Tensor,
    K: int = 1,
    batch_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched brute-force KNN, chunked over queries to bound memory."""
    B, N, _ = query.shape
    target.shape[1]
    device = query.device

    all_dists = torch.zeros(B, N, K, device=device)
    all_idx = torch.zeros(B, N, K, dtype=torch.long, device=device)

    for b in range(B):
        query_b = query[b]
        target_b = target[b]
        target_sq = (target_b**2).sum(dim=-1)

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            query_batch = query_b[start:end]
            query_sq = (query_batch**2).sum(dim=-1, keepdim=True)
            cross = query_batch @ target_b.T
            dist_sq = query_sq + target_sq.unsqueeze(0) - 2 * cross
            dists_batch, idx_batch = torch.topk(dist_sq, k=K, dim=-1, largest=False)
            all_dists[b, start:end] = dists_batch
            all_idx[b, start:end] = idx_batch

    return all_dists, all_idx


def require_face_center(avatar: FlameGaussianModel) -> torch.Tensor:
    face_center = avatar.face_center
    if face_center is None:
        raise RuntimeError("Avatar face_center is not initialized.")
    return face_center


def require_face_orien_mat(avatar: FlameGaussianModel) -> torch.Tensor:
    face_orien_mat = avatar.face_orien_mat
    if face_orien_mat is None:
        raise RuntimeError("Avatar face_orien_mat is not initialized.")
    return face_orien_mat


def require_face_orien_quat(avatar: FlameGaussianModel) -> torch.Tensor:
    face_orien_quat = avatar.face_orien_quat
    if face_orien_quat is None:
        raise RuntimeError("Avatar face_orien_quat is not initialized.")
    return face_orien_quat


def require_face_scaling(avatar: FlameGaussianModel) -> torch.Tensor:
    face_scaling = avatar.face_scaling
    if face_scaling is None:
        raise RuntimeError("Avatar face_scaling is not initialized.")
    return face_scaling


@dataclass
class OptimizeAccessoryConfig:
    """Configuration for accessory post-processing and FLAME binding."""

    avatar_dir: Path
    """Avatar directory with point_cloud.ply and flame_param.npz."""

    accessory_path: Path
    """Aligned accessory PLY (output of align_accessory.py)."""

    output_dir: Optional[Path] = None
    """Output root for the combined avatar (default: next to avatar_dir)."""

    num_iterations: int = 10
    """Collision resolution iterations."""

    collision_threshold: float = 0.0
    """Collision distance threshold in meters (0 = only inside the mesh)."""

    collision_margin: float = 0.001
    """Extra margin to push the accessory off the mesh surface."""

    prune_radius: float = 0.003
    """Prune avatar Gaussians within this radius of the accessory."""

    skip_collision_resolution: bool = False
    """Skip collision resolution."""

    sh_degree: int = 3
    """Spherical harmonics degree."""

    verbose: bool = False
    """Print progress."""

    save_accessory_only: bool = False
    """Also save the bound accessory PLY separately."""

    rigid_binding: bool = True
    """Bind the whole accessory to a single anchor face."""

    anchor_region: str = "nose"
    """FLAME region for anchor face selection (e.g. nose, forehead, face, eye_region)."""

    anchor_strategy: str = "centroid"
    """Anchor selection: 'centroid' or 'density'."""


def compute_mesh_face_data(avatar: FlameGaussianModel) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FLAME face centers (F, 3), unit normals (F, 3) and triangle vertices (F, 3, 3)."""
    verts = avatar.verts.squeeze(0)  # (V, 3)
    faces = avatar.flame_model.faces  # (F, 3) indices
    
    v0 = verts[faces[:, 0]]  # (F, 3)
    v1 = verts[faces[:, 1]]  # (F, 3)
    v2 = verts[faces[:, 2]]  # (F, 3)
    
    face_vertices = torch.stack([v0, v1, v2], dim=1)  # (F, 3, 3)
    face_centers = face_vertices.mean(dim=1)  # (F, 3)
    
    face_normals = compute_face_normals(verts, faces)  # (F, 3)
    face_normals = safe_normalize(face_normals)
    
    return face_centers, face_normals, face_vertices


def detect_mesh_collisions(
    points: torch.Tensor,
    face_centers: torch.Tensor,
    face_normals: torch.Tensor,
    threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return nearest face index, signed distance (negative = inside) and collision mask per point."""
    dists, idx = knn_points_torch(
        points.unsqueeze(0),
        face_centers.unsqueeze(0),
        K=1,
    )
    nearest_face_idx = idx[0, :, 0]  # (N,)
    
    nearest_center = face_centers[nearest_face_idx]  # (N, 3)
    nearest_normal = face_normals[nearest_face_idx]  # (N, 3)
    
    displacement = points - nearest_center  # (N, 3)
    signed_dist = (displacement * nearest_normal).sum(dim=-1)  # (N,)
    
    collision_mask = signed_dist < threshold
    
    return nearest_face_idx, signed_dist, collision_mask


def resolve_mesh_collisions_rigid(
    acc_xyz: torch.Tensor,
    face_centers: torch.Tensor,
    face_normals: torch.Tensor,
    threshold: float,
    margin: float,
    num_iterations: int,
    verbose: bool = False,
) -> torch.Tensor:
    """Translate the accessory as a rigid body, with damping, until no point penetrates the mesh."""
    current_xyz = acc_xyz.clone()
    damping = 0.8
    
    for iter_idx in range(num_iterations):
        nearest_idx, signed_dist, collision_mask = detect_mesh_collisions(
            current_xyz, face_centers, face_normals, threshold
        )
        
        penetration_mask = signed_dist < 0
        num_penetrations = penetration_mask.sum().item()
        min_dist = signed_dist.min().item()
        
        if verbose:
            print(f"  Iteration {iter_idx + 1}: {num_penetrations} penetrations, min_dist={min_dist:.4f}")
        
        if num_penetrations == 0 or min_dist >= 0:
            if verbose:
                print("  No mesh penetrations, stopping.")
            break
        
        penetrating_dists = signed_dist[penetration_mask]
        penetrating_normals = face_normals[nearest_idx[penetration_mask]]
        
        push_amounts = margin - penetrating_dists
        push_vectors = push_amounts.unsqueeze(-1) * penetrating_normals  # (M, 3)
        
        # Depth-weighted mean push direction
        weights = push_amounts / push_amounts.sum()
        avg_push = (push_vectors * weights.unsqueeze(-1)).sum(dim=0)
        
        max_penetration = (-penetrating_dists).max().item()
        push_magnitude = max_penetration + margin
        avg_push_norm = avg_push.norm().clamp(min=1e-8)
        
        translation = damping * push_magnitude * (avg_push / avg_push_norm)
        current_xyz = current_xyz + translation
        
        damping = max(0.3, damping * 0.95)
    
    return current_xyz


def compute_flame_bindings(
    acc_xyz: torch.Tensor,
    avatar: FlameGaussianModel,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bind each accessory Gaussian to its nearest FLAME face."""
    face_centers = require_face_center(avatar)  # (F, 3)
    num_faces = face_centers.shape[0]

    dists, idx = knn_points_torch(
        acc_xyz.unsqueeze(0),
        face_centers.unsqueeze(0),
        K=1,
    )
    binding = idx[0, :, 0].int()

    binding_counter = torch.zeros(num_faces, dtype=torch.int32, device=acc_xyz.device)
    binding_counter.scatter_add_(0, binding.long(), torch.ones_like(binding, dtype=torch.int32))

    return binding, binding_counter


def compute_anchor_face(
    acc_xyz: torch.Tensor,
    avatar: FlameGaussianModel,
    anchor_region: str = "nose",
    anchor_strategy: str = "centroid",
    verbose: bool = False,
) -> int:
    """Pick one anchor face in a FLAME region: closest to the accessory centroid, or with most Gaussians nearby."""
    region_fids = avatar.flame_model.mask.get_fid_by_region([anchor_region])

    if len(region_fids) == 0:
        raise ValueError(f"No faces found for region '{anchor_region}'")

    region_face_centers = require_face_center(avatar)[region_fids]  # (R, 3)

    if anchor_strategy == "centroid":
        acc_centroid = acc_xyz.mean(dim=0, keepdim=True)  # (1, 3)
        dists = (region_face_centers - acc_centroid).norm(dim=-1)
        best_local_idx = dists.argmin()

    elif anchor_strategy == "density":
        dists_all, idx_all = knn_points_torch(
            acc_xyz.unsqueeze(0),
            region_face_centers.unsqueeze(0),
            K=1,
        )
        counts = torch.zeros(len(region_fids), device=acc_xyz.device)
        counts.scatter_add_(0, idx_all[0, :, 0], torch.ones(acc_xyz.shape[0], device=acc_xyz.device))
        best_local_idx = counts.argmax()

    else:
        raise ValueError(f"Unknown anchor strategy: {anchor_strategy}")

    anchor_face_idx = int(region_fids[best_local_idx].item())

    if verbose:
        print(f"  Anchor face {anchor_face_idx} selected from {len(region_fids)} faces in '{anchor_region}' region")

    return anchor_face_idx


def compute_rigid_binding(
    acc_xyz: torch.Tensor,
    avatar: FlameGaussianModel,
    anchor_face_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bind every Gaussian to one anchor face so the accessory moves rigidly."""
    N = acc_xyz.shape[0]
    num_faces = require_face_center(avatar).shape[0]
    device = acc_xyz.device

    binding = torch.full((N,), anchor_face_idx, dtype=torch.int32, device=device)

    binding_counter = torch.zeros(num_faces, dtype=torch.int32, device=device)
    binding_counter[anchor_face_idx] = N

    return binding, binding_counter


def transform_to_local_coordinates(
    acc_xyz: torch.Tensor,
    binding: torch.Tensor,
    avatar: FlameGaussianModel,
) -> torch.Tensor:
    """Map world-space positions to face-local coordinates."""
    binding_long = binding.long()
    face_center = require_face_center(avatar)[binding_long]
    face_orien_mat = require_face_orien_mat(avatar)[binding_long]
    face_scaling = require_face_scaling(avatar)[binding_long]

    centered = acc_xyz - face_center
    unscaled = centered / face_scaling
    local_xyz = torch.bmm(face_orien_mat.transpose(1, 2), unscaled.unsqueeze(-1)).squeeze(-1)

    return local_xyz


def transform_rotations_to_local(
    acc_rotation: torch.Tensor,
    binding: torch.Tensor,
    avatar: FlameGaussianModel,
) -> torch.Tensor:
    """Map world-space rotation quaternions (wxyz) to the face-local frame."""
    from roma import quat_inverse, quat_product

    binding_long = binding.long()
    face_quat = require_face_orien_quat(avatar)[binding_long]

    def wxyz_to_xyzw(q):
        return torch.cat([q[:, 1:], q[:, :1]], dim=-1)

    def xyzw_to_wxyz(q):
        return torch.cat([q[:, -1:], q[:, :-1]], dim=-1)

    face_quat_xyzw = wxyz_to_xyzw(face_quat)
    acc_quat_xyzw = wxyz_to_xyzw(acc_rotation)
    face_quat_inv = quat_inverse(face_quat_xyzw)
    local_quat_xyzw = quat_product(face_quat_inv, acc_quat_xyzw)

    return xyzw_to_wxyz(local_quat_xyzw)


def transform_scaling_to_local(
    acc_scaling: torch.Tensor,
    binding: torch.Tensor,
    avatar: FlameGaussianModel,
) -> torch.Tensor:
    """Map log-scales to the face-local frame."""
    binding_long = binding.long()
    face_scaling = require_face_scaling(avatar)[binding_long]
    local_scaling = acc_scaling - torch.log(face_scaling)
    return local_scaling


def prune_avatar_gaussians(
    avatar: FlameGaussianModel,
    accessory_xyz: torch.Tensor,
    prune_radius: float,
    verbose: bool = False,
) -> torch.Tensor:
    """Return a keep mask over avatar Gaussians, dropping those within prune_radius of the accessory."""
    avatar_xyz = avatar.get_xyz  # (N_avatar, 3)
    
    dists, _ = knn_points_torch(
        avatar_xyz.unsqueeze(0),
        accessory_xyz.unsqueeze(0),
        K=1,
    )
    min_dist = dists[0, :, 0].sqrt()  # (N_avatar,)
    
    prune_mask = min_dist < prune_radius
    keep_mask = ~prune_mask
    
    if verbose:
        print(f"Pruning {prune_mask.sum().item()} avatar Gaussians that intersect accessory")
    
    return keep_mask


def _detect_sh_degree(path: Path) -> int:
    """Infer the SH degree from the number of f_rest properties."""
    plydata = PlyData.read(str(path))
    f_rest_count = sum(1 for p in plydata.elements[0].properties if p.name.startswith("f_rest_"))
    if f_rest_count == 0:
        return 0
    sh_degree = int((f_rest_count // 3 + 1) ** 0.5) - 1
    return sh_degree


def get_accessory_name_from_path(accessory_path: Path) -> str:
    """Accessory name: the first underscore-separated token of the file stem."""
    stem = accessory_path.stem
    parts = stem.split("_")
    return parts[0] if parts else "accessory"


def load_ply_data(ply_path: Path) -> dict:
    """Read all vertex properties of a PLY as numpy arrays."""
    plydata = PlyData.read(str(ply_path))
    vertex_data = plydata["vertex"]
    data = {}
    for prop in vertex_data.properties:
        data[prop.name] = np.asarray(vertex_data[prop.name])
    return data


def combine_and_save_ply(
    avatar_data: dict,
    accessory_data: dict,
    keep_mask: np.ndarray,
    output_path: Path,
    sh_degree: int = 3,
    verbose: bool = False,
) -> Tuple[int, int, int]:
    """Concatenate pruned avatar and accessory data into one PLY; return (n_avatar_kept, n_accessory, n_total)."""
    n_avatar_orig = len(avatar_data["x"])
    n_avatar_kept = keep_mask.sum()
    n_accessory = len(accessory_data["x"])
    n_total = n_avatar_kept + n_accessory
    
    if verbose:
        print(f"Avatar: {n_avatar_orig} -> {n_avatar_kept} (pruned {n_avatar_orig - n_avatar_kept})")
        print(f"Accessory: {n_accessory}")
        print(f"Total: {n_total}")
    
    attr_list = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attr_list.append(f"f_dc_{i}")
    n_rest = 3 * ((sh_degree + 1) ** 2 - 1)
    for i in range(n_rest):
        attr_list.append(f"f_rest_{i}")
    attr_list.append("opacity")
    for i in range(3):
        attr_list.append(f"scale_{i}")
    for i in range(4):
        attr_list.append(f"rot_{i}")
    attr_list.append("binding_0")
    attr_list.append("is_accessory")
    
    dtype_full = [(attr, "f4") for attr in attr_list]
    combined = np.zeros(n_total, dtype=dtype_full)
    
    for attr in attr_list:
        if attr == "is_accessory":
            combined[attr][:n_avatar_kept] = 0
        elif attr in avatar_data:
            combined[attr][:n_avatar_kept] = avatar_data[attr][keep_mask]
        else:
            combined[attr][:n_avatar_kept] = 0
    
    for attr in attr_list:
        if attr == "is_accessory":
            combined[attr][n_avatar_kept:] = 1
        elif attr in accessory_data:
            combined[attr][n_avatar_kept:] = accessory_data[attr]
        else:
            combined[attr][n_avatar_kept:] = 0
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    el = PlyElement.describe(combined, "vertex")
    PlyData([el]).write(str(output_path))
    
    return n_avatar_kept, n_accessory, n_total


def optimize_accessory_fit(cfg: OptimizeAccessoryConfig) -> None:
    """Bind the accessory to the avatar and write the combined PLY, metadata and a frontal render."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    accessory_name = get_accessory_name_from_path(cfg.accessory_path)
    if cfg.output_dir is None:
        output_dir = cfg.avatar_dir.parent / cfg.avatar_dir.name / accessory_name
    else:
        output_dir = cfg.output_dir / cfg.avatar_dir.name / accessory_name

    if cfg.verbose:
        print(f"Loading avatar from {cfg.avatar_dir}...")

    avatar = FlameGaussianModel(cfg.sh_degree)
    avatar.load_ply(str(cfg.avatar_dir / "point_cloud.ply"), has_target=False)

    neutral_param = {
        "expr": torch.zeros(1, avatar.n_expr).to(device),
        "rotation": torch.zeros(1, 3).to(device),
        "neck": torch.zeros(1, 3).to(device),
        "jaw": torch.zeros(1, 3).to(device),
        "eyes": torch.zeros(1, 6).to(device),
        "translation": torch.zeros(1, 3).to(device),
    }
    avatar.update_mesh_by_param_dict(neutral_param)

    if cfg.verbose:
        print(f"Avatar loaded: {avatar._xyz.shape[0]} Gaussians")
        print(f"FLAME mesh: {require_face_center(avatar).shape[0]} faces")

    avatar_sh_degree = _detect_sh_degree(cfg.avatar_dir / "point_cloud.ply")
    if cfg.verbose:
        print(f"Avatar SH degree: {avatar_sh_degree}")

    if cfg.verbose:
        print(f"Loading accessory from {cfg.accessory_path}...")

    accessory_sh_degree = _detect_sh_degree(cfg.accessory_path)
    accessory = GaussianModel(accessory_sh_degree)
    accessory.load_ply(str(cfg.accessory_path))

    if cfg.verbose:
        print(f"Accessory loaded: {accessory._xyz.shape[0]} Gaussians (SH degree {accessory_sh_degree})")

    face_centers, face_normals, _ = compute_mesh_face_data(avatar)

    acc_xyz = accessory._xyz.clone()

    if cfg.skip_collision_resolution:
        if cfg.verbose:
            print("Skipping collision resolution (--skip-collision-resolution)")
    else:
        if cfg.verbose:
            print("Resolving collisions with FLAME mesh (rigid body mode)...")

        acc_xyz = resolve_mesh_collisions_rigid(
            acc_xyz,
            face_centers,
            face_normals,
            cfg.collision_threshold,
            cfg.collision_margin,
            cfg.num_iterations,
            cfg.verbose,
        )

        _, signed_dist, collision_mask = detect_mesh_collisions(
            acc_xyz, face_centers, face_normals, cfg.collision_threshold
        )
        if cfg.verbose:
            print(f"Final: {collision_mask.sum().item()} mesh collisions remaining, min_dist={signed_dist.min().item():.4f}")

    if cfg.verbose:
        print("Computing FLAME face bindings...")

    anchor_face_idx = None
    if cfg.rigid_binding:
        if cfg.verbose:
            print(f"  Using rigid binding (anchor_region='{cfg.anchor_region}', strategy='{cfg.anchor_strategy}')")

        anchor_face_idx = compute_anchor_face(
            acc_xyz, avatar, cfg.anchor_region, cfg.anchor_strategy, cfg.verbose
        )
        binding, binding_counter = compute_rigid_binding(acc_xyz, avatar, anchor_face_idx)
    else:
        binding, binding_counter = compute_flame_bindings(acc_xyz, avatar)

        if cfg.verbose:
            used_faces = (binding_counter > 0).sum().item()
            print(f"  Per-Gaussian binding to {used_faces} unique faces")

    if cfg.verbose:
        print("Transforming accessory to local coordinates...")

    local_xyz = transform_to_local_coordinates(acc_xyz, binding, avatar)
    acc_rotation = accessory._rotation.clone()
    local_rotation = transform_rotations_to_local(acc_rotation, binding, avatar)
    acc_scaling = accessory._scaling.clone()
    local_scaling = transform_scaling_to_local(acc_scaling, binding, avatar)

    with torch.no_grad():
        accessory._xyz = nn.Parameter(local_xyz)
        accessory._rotation = nn.Parameter(local_rotation)
        accessory._scaling = nn.Parameter(local_scaling)
        accessory.binding = binding
        accessory.binding_counter = binding_counter

    if cfg.save_accessory_only:
        bound_path = cfg.accessory_path.parent / (cfg.accessory_path.stem + "_bound.ply")
        accessory.save_ply(str(bound_path))
        if cfg.verbose:
            print(f"Bound accessory saved to {bound_path}")

    # Borrow the avatar's face frames so get_xyz returns world-space positions
    accessory.face_center = avatar.face_center
    accessory.face_orien_mat = avatar.face_orien_mat
    accessory.face_orien_quat = avatar.face_orien_quat
    accessory.face_scaling = avatar.face_scaling
    
    accessory_world_xyz = accessory.get_xyz

    if cfg.verbose:
        print(f"Pruning avatar Gaussians that intersect with accessory (radius={cfg.prune_radius})...")

    keep_mask = prune_avatar_gaussians(avatar, accessory_world_xyz, cfg.prune_radius, cfg.verbose)
    keep_mask_np = keep_mask.cpu().numpy()

    avatar_data = load_ply_data(cfg.avatar_dir / "point_cloud.ply")
    
    accessory_data = {}
    accessory_data["x"] = accessory._xyz[:, 0].detach().cpu().numpy()
    accessory_data["y"] = accessory._xyz[:, 1].detach().cpu().numpy()
    accessory_data["z"] = accessory._xyz[:, 2].detach().cpu().numpy()
    accessory_data["nx"] = np.zeros_like(accessory_data["x"])
    accessory_data["ny"] = np.zeros_like(accessory_data["x"])
    accessory_data["nz"] = np.zeros_like(accessory_data["x"])
    
    f_dc = accessory._features_dc.detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
    for i in range(3):
        accessory_data[f"f_dc_{i}"] = f_dc[:, i]
    
    f_rest = accessory._features_rest.detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
    for i in range(f_rest.shape[1]):
        accessory_data[f"f_rest_{i}"] = f_rest[:, i]
    
    accessory_data["opacity"] = accessory._opacity.detach().cpu().numpy().flatten()
    
    scale = accessory._scaling.detach().cpu().numpy()
    for i in range(3):
        accessory_data[f"scale_{i}"] = scale[:, i]
    
    rot = accessory._rotation.detach().cpu().numpy()
    for i in range(4):
        accessory_data[f"rot_{i}"] = rot[:, i]
    
    accessory_data["binding_0"] = accessory.binding.detach().cpu().numpy().astype(np.float32)

    if cfg.verbose:
        print("Combining avatar and accessory...")

    output_ply = output_dir / "point_cloud.ply"
    n_kept, n_acc, n_total = combine_and_save_ply(
        avatar_data, accessory_data, keep_mask_np, output_ply, avatar_sh_degree, cfg.verbose
    )

    flame_src = cfg.avatar_dir / "flame_param.npz"
    flame_dst = output_dir / "flame_param.npz"
    shutil.copy(flame_src, flame_dst)

    metadata_path = output_dir / "accessory_info.txt"
    with open(metadata_path, "w") as f:
        f.write(f"accessory_name: {accessory_name}\n")
        f.write(f"accessory_source: {cfg.accessory_path}\n")
        f.write(f"avatar_source: {cfg.avatar_dir}\n")
        f.write(f"avatar_points_original: {len(avatar_data['x'])}\n")
        f.write(f"avatar_points_kept: {n_kept}\n")
        f.write(f"avatar_points_pruned: {len(avatar_data['x']) - n_kept}\n")
        f.write(f"accessory_points: {n_acc}\n")
        f.write(f"total_points: {n_total}\n")
        f.write(f"collision_threshold: {cfg.collision_threshold}\n")
        f.write(f"collision_margin: {cfg.collision_margin}\n")
        f.write(f"prune_radius: {cfg.prune_radius}\n")
        f.write(f"rigid_binding: {cfg.rigid_binding}\n")
        if cfg.rigid_binding:
            f.write(f"anchor_region: {cfg.anchor_region}\n")
            f.write(f"anchor_strategy: {cfg.anchor_strategy}\n")
            f.write(f"anchor_face_idx: {anchor_face_idx}\n")

    print(f"\nCombined avatar saved to: {output_dir}")
    print(f"  - Avatar: {len(avatar_data['x'])} -> {n_kept} (pruned {len(avatar_data['x']) - n_kept})")
    print(f"  - Accessory: {n_acc}")
    print(f"  - Total: {n_total}")

    from kent.rendering.camera import render_frontal
    renders_dir = output_dir.parent.parent.parent / "renders"
    frontal_path = render_frontal(
        output_ply,
        renders_dir / f"{cfg.avatar_dir.name}_{accessory_name}.png",
    )
    print(f"Frontal render saved to: {frontal_path}")


def main():
    cfg = tyro.cli(OptimizeAccessoryConfig)
    optimize_accessory_fit(cfg)


if __name__ == "__main__":
    main()
