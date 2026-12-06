"""Interactive GUI to place, rotate and scale accessories on a FLAME Gaussian avatar,
bind them to the mesh and export the combined scene.

Usage:
    uv run python scripts/align_accessory.py --avatars-dir datasets/Avatars/avatars
"""

import sys
from pathlib import Path

from kent.config import AVATARS_ACCESSORIZED_DIR, GAUSSIAN_AVATARS_DIR

if str(GAUSSIAN_AVATARS_DIR) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_AVATARS_DIR))

import json
import math
import time
from dataclasses import dataclass, field
from typing import Literal, Optional, cast

import dearpygui.dearpygui as dpg
import numpy as np
import torch
import tyro
from gaussian_renderer import render
from scene.flame_gaussian_model import FlameGaussianModel
from scene.gaussian_model import GaussianModel
from scipy.spatial.transform import Rotation as R

from kent.rendering.model import reset_flame_params
from utils.viewer_utils import Mini3DViewer, Mini3DViewerConfig


class CombinedGaussianModel:
    """Presents several Gaussian models as one, for joint depth-sorted rendering."""

    def __init__(self, models: list[GaussianModel]):
        self.models = [m for m in models if m is not None]
        if not self.models:
            raise ValueError("At least one model must be provided")

        self.active_sh_degree = max(m.active_sh_degree for m in self.models)
        self.max_sh_degree = max(m.max_sh_degree for m in self.models)

    def _pad_sh_features(self, features_dc, features_rest, target_sh_degree):
        """Zero-pad higher-order SH coefficients up to target_sh_degree."""
        current_rest_dim = features_rest.shape[1]
        target_rest_dim = (target_sh_degree + 1) ** 2 - 1

        if current_rest_dim < target_rest_dim:
            padding = torch.zeros(
                features_rest.shape[0],
                target_rest_dim - current_rest_dim,
                features_rest.shape[2],
                device=features_rest.device,
                dtype=features_rest.dtype
            )
            features_rest = torch.cat([features_rest, padding], dim=1)

        return features_dc, features_rest

    @property
    def get_xyz(self):
        return torch.cat([m.get_xyz for m in self.models], dim=0)

    @property
    def get_rotation(self):
        return torch.cat([m.get_rotation for m in self.models], dim=0)

    @property
    def get_scaling(self):
        return torch.cat([m.get_scaling for m in self.models], dim=0)

    @property
    def get_opacity(self):
        return torch.cat([m.get_opacity for m in self.models], dim=0)

    @property
    def get_features(self):
        """Concatenate features, padding lower SH degree models as needed."""
        all_features = []
        for m in self.models:
            dc = m._features_dc
            rest = m._features_rest
            dc, rest = self._pad_sh_features(dc, rest, self.max_sh_degree)
            all_features.append(torch.cat([dc, rest], dim=1))
        return torch.cat(all_features, dim=0)


@dataclass
class PipelineConfig:
    debug: bool = False
    compute_cov3D_python: bool = False
    convert_SHs_python: bool = False
    antialiasing: bool = False


@dataclass
class Config(Mini3DViewerConfig):
    W: int = 1600
    """GUI width."""
    H: int = 900
    """GUI height."""
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    """Gaussian splatting render settings."""
    cam_convention: Literal["opengl", "opencv"] = "opencv"
    """Camera convention."""
    avatars_dir: Optional[Path] = None
    """Directory of subject subdirs, each with point_cloud.ply and flame_param.npz."""
    avatar_id: Optional[str] = None
    """Initial subject (default: first alphabetically)."""
    accessory_path: Optional[Path] = None
    """Accessory PLY to load on startup."""
    sh_degree: int = 3
    """Spherical harmonics degree."""
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """GUI background color."""
    save_folder: Path = Path("./aligned_accessories")
    """Folder for saved aligned accessory PLYs and transform JSONs."""
    export_output_dir: Path = AVATARS_ACCESSORIZED_DIR
    """Export Scene root: <export_output_dir>/<accessory_name>/avatars/<subject>/."""
    accessory_name: str = "accessory"
    """Accessory type (e.g. "glasses", "hat"); subdir under export_output_dir."""


class AccessoryTransform:
    """Translation, Euler rotation and scale state of an accessory."""

    def __init__(self):
        self.translation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.rotation_euler = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # degrees
        self.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.uniform_scale = 1.0

    def get_transform_matrix(self) -> np.ndarray:
        """Return the 4x4 matrix T @ R @ S."""
        S = np.diag([self.scale[0] * self.uniform_scale,
                     self.scale[1] * self.uniform_scale,
                     self.scale[2] * self.uniform_scale, 1.0])

        rot = R.from_euler('xyz', self.rotation_euler, degrees=True)
        R_mat = np.eye(4)
        R_mat[:3, :3] = rot.as_matrix()

        T = np.eye(4)
        T[:3, 3] = self.translation

        return T @ R_mat @ S

    def get_rotation_quaternion(self) -> np.ndarray:
        """Rotation as a WXYZ quaternion."""
        rot = R.from_euler('xyz', self.rotation_euler, degrees=True)
        quat_xyzw = rot.as_quat(canonical=False)
        return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

    def reset(self):
        """Reset to identity."""
        self.translation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.rotation_euler = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.uniform_scale = 1.0

    def to_dict(self) -> dict:
        """Serialize to a dict."""
        return {
            'translation': self.translation.tolist(),
            'rotation_euler_deg': self.rotation_euler.tolist(),
            'scale': self.scale.tolist(),
            'uniform_scale': float(self.uniform_scale),
        }

    def from_dict(self, d: dict):
        """Load from a dict."""
        self.translation = np.array(d.get('translation', [0, 0, 0]), dtype=np.float32)
        self.rotation_euler = np.array(d.get('rotation_euler_deg', [0, 0, 0]), dtype=np.float32)
        self.scale = np.array(d.get('scale', [1, 1, 1]), dtype=np.float32)
        self.uniform_scale = float(d.get('uniform_scale', 1.0))

    def save_json(self, path: Path):
        """Save to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    def load_json(self, path: Path):
        """Load from JSON."""
        with open(path, 'r') as f:
            self.from_dict(json.load(f))


class AccessoryAligner(Mini3DViewer):
    """Viewer for aligning, binding and exporting accessories on an avatar."""

    cfg: Config
    avatar: FlameGaussianModel
    avatar_dir: Path
    available_subjects: list[str]

    def __init__(self, cfg: Config):
        self.cfg = cfg

        print("Initializing Avatar...")
        self.init_avatar()

        self.accessory: Optional[GaussianModel | FlameGaussianModel] = None
        self.accessory_original_xyz: Optional[torch.Tensor] = None
        self.accessory_original_rotation: Optional[torch.Tensor] = None
        self.accessory_original_scaling: Optional[torch.Tensor] = None
        self.accessory_transform = AccessoryTransform()
        self.accessory_path: Optional[Path] = None
        self._current_label: Optional[str] = None
        # Bound accessories kept in the scene so several can be placed in one session
        self.committed_accessories: list[GaussianModel] = []
        self.committed_labels: list[str] = []
        self.selected_committed_idx: Optional[int] = None

        self.show_avatar = True
        self.show_accessory = True

        super().__init__(cfg, "Accessory Alignment Tool")

        if self.cfg.accessory_path is not None:
            self.load_accessory(self.cfg.accessory_path)

    def init_avatar(self):
        """Discover subjects under avatars_dir and load the initial one at neutral pose."""
        if self.cfg.avatars_dir is None:
            raise ValueError("avatars_dir must be specified")

        avatars_dir = Path(self.cfg.avatars_dir)
        if not avatars_dir.is_dir():
            raise FileNotFoundError(f"avatars_dir not found: {avatars_dir}")

        self.available_subjects = sorted(
            d.name for d in avatars_dir.iterdir()
            if d.is_dir() and (d / "point_cloud.ply").is_file() and (d / "flame_param.npz").is_file()
        )
        if not self.available_subjects:
            raise FileNotFoundError(f"no subject subdirs (point_cloud.ply + flame_param.npz) under {avatars_dir}")

        subject = self.cfg.avatar_id if self.cfg.avatar_id in self.available_subjects else self.available_subjects[0]
        self.avatar_dir = avatars_dir / subject

        self.avatar = FlameGaussianModel(self.cfg.sh_degree)
        self.avatar.load_ply(str(self.avatar_dir / "point_cloud.ply"), has_target=False)
        reset_flame_params(self.avatar)

        print(f"Avatar loaded: {self.avatar._xyz.shape[0]} Gaussians from {self.avatar_dir}")

    def reload_avatar(self, new_avatar_dir: Path):
        """Load a new avatar, keeping the accessory being edited at its current world pose."""
        point_cloud_path = new_avatar_dir / "point_cloud.ply"
        flame_param_path = new_avatar_dir / "flame_param.npz"

        if not point_cloud_path.exists():
            print(f"Point cloud not found: {point_cloud_path}")
            return
        if not flame_param_path.exists():
            print(f"FLAME params not found: {flame_param_path}")
            return

        # Unbind before swapping the avatar: world geometry must be resolved against the old
        # avatar's face frames, otherwise the scale picks up a fs_new/fs_old factor.
        auto_label = None
        pending_editable: Optional[GaussianModel] = None
        pending_label = "accessory"
        if self.accessory is not None and self.accessory.binding is not None:
            self._unbind_model_to_world(self.accessory)
            pending_editable = self.accessory
            pending_label = self._current_label or "accessory"
            auto_label = pending_label
        elif self.accessory is None and self.committed_accessories:
            idx = self.selected_committed_idx
            if idx is None or not (0 <= idx < len(self.committed_accessories)):
                idx = len(self.committed_accessories) - 1
            pending_editable = self.committed_accessories.pop(idx)
            pending_label = self.committed_labels.pop(idx)
            self._unbind_model_to_world(pending_editable)
            self.selected_committed_idx = None
            auto_label = pending_label

        self.avatar = FlameGaussianModel(self.cfg.sh_degree)
        self.avatar.load_ply(str(point_cloud_path), has_target=False)
        reset_flame_params(self.avatar)
        self.avatar_dir = new_avatar_dir

        # Still-bound committed accessories re-resolve against the new mesh
        for acc in self.committed_accessories:
            if acc.binding is not None:
                acc.face_center = self.avatar.face_center
                acc.face_orien_mat = self.avatar.face_orien_mat
                acc.face_orien_quat = self.avatar.face_orien_quat
                acc.face_scaling = self.avatar.face_scaling

        if pending_editable is not None:
            self._set_editable_accessory(pending_editable, pending_label)
        self._refresh_committed_ui()

        self.need_update = True
        print(f"New avatar loaded: {self.avatar._xyz.shape[0]} Gaussians from {new_avatar_dir}")
        if dpg.does_item_exist("_avatar_status"):
            dpg.set_value("_avatar_status", f"{new_avatar_dir.name}  ({self.avatar._xyz.shape[0]} pts)")
        if dpg.does_item_exist("_combo_avatar") and new_avatar_dir.name in self.available_subjects:
            dpg.set_value("_combo_avatar", new_avatar_dir.name)
        if auto_label is not None:
            self._status(f"Loaded {new_avatar_dir.name}; auto-unbound '{auto_label}' — rescale it to the new face")
            if self.committed_accessories:
                print(f"  note: {len(self.committed_accessories)} other committed accessory(ies) kept bound")

    def _detect_sh_degree(self, path: Path) -> int:
        """Infer the SH degree from the number of f_rest properties."""
        from plyfile import PlyData
        plydata = PlyData.read(str(path))
        f_rest_count = sum(1 for p in plydata.elements[0].properties if p.name.startswith("f_rest_"))
        # f_rest_count = 3 * ((d + 1)^2 - 1)
        if f_rest_count == 0:
            return 0
        sh_degree = int(math.sqrt(f_rest_count // 3 + 1)) - 1
        return sh_degree

    def load_accessory(self, path: Path):
        """Load an accessory PLY and reset its transform."""
        path = Path(path)
        if not path.exists():
            print(f"Accessory file not found: {path}")
            return

        print(f"Loading accessory: {path}")
        sh_degree = self._detect_sh_degree(path)
        print(f"Detected SH degree: {sh_degree}")
        self.accessory = GaussianModel(sh_degree)
        self.accessory.load_ply(str(path))
        self.accessory_path = path
        self._current_label = path.stem

        if self.accessory.binding is not None:
            print("Accessory has FLAME binding, copying mesh properties from avatar...")
            self.accessory.face_center = self.avatar.face_center
            self.accessory.face_orien_mat = self.avatar.face_orien_mat # type: ignore[assignment]
            self.accessory.face_orien_quat = self.avatar.face_orien_quat # type: ignore[assignment]
            self.accessory.face_scaling = self.avatar.face_scaling # type: ignore[assignment]
            # _xyz is face-local for bound accessories; get_xyz returns world coordinates
            self.accessory_original_xyz = self.accessory.get_xyz.clone()
            self.accessory_original_rotation = self.accessory.get_rotation.clone()
            self.accessory_original_scaling = self.accessory.get_scaling.clone()
            unique_faces = len(torch.unique(self.accessory.binding))
            print(f"Bound to {unique_faces} unique faces")
        else:
            self.accessory_original_xyz = self.accessory._xyz.clone()
            self.accessory_original_rotation = self.accessory._rotation.clone()
            self.accessory_original_scaling = self.accessory._scaling.clone()

        self.accessory_path = path

        self.accessory_transform.reset()
        self.update_accessory_transform()

        print(f"Accessory loaded: {self.accessory._xyz.shape[0]} Gaussians")
        self.need_update = True

    def update_accessory_transform(self):
        """Apply the current transform to the accessory, relative to its stored original."""
        if self.accessory is None or self.accessory_original_xyz is None:
            return

        # Bound accessories ride the head; the free transform is disabled
        if self.accessory.binding is not None:
            self.need_update = True
            return

        transform = self.accessory_transform

        torch.from_numpy(transform.get_transform_matrix()[:3, :3]).float().cuda()
        t = torch.from_numpy(transform.translation).float().cuda()

        scale_factors = torch.tensor([
            transform.scale[0] * transform.uniform_scale,
            transform.scale[1] * transform.uniform_scale,
            transform.scale[2] * transform.uniform_scale
        ]).float().cuda()

        scaled_xyz = self.accessory_original_xyz * scale_factors[None, :]

        rot = R.from_euler('xyz', transform.rotation_euler, degrees=True)
        rot_matrix = torch.from_numpy(rot.as_matrix()).float().cuda()
        rotated_xyz = torch.mm(scaled_xyz, rot_matrix.T)

        new_xyz = rotated_xyz + t[None, :]

        with torch.no_grad():
            self.accessory._xyz.copy_(new_xyz)

            assert self.accessory_original_scaling is not None
            log_scale_delta = torch.log(scale_factors)
            new_scaling = self.accessory_original_scaling + log_scale_delta[None, :]
            self.accessory._scaling.copy_(new_scaling)

        self.need_update = True

    def save_accessory(self, path: Path):
        """Save the accessory PLY."""
        if self.accessory is None:
            print("No accessory loaded")
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.accessory.save_ply(str(path))
        print(f"Accessory saved to: {path}")

    def _status(self, msg: str):
        print(msg)
        if dpg.does_item_exist("_bind_status"):
            dpg.set_value("_bind_status", msg)

    def bind_accessory(self, anchor: str = "closest", resolve_collisions: bool = False) -> bool:
        """Bind the accessory to FLAME faces, baking the current transform into face-local coordinates.

        anchor: "closest" (single face nearest the centroid), "per-Gaussian" (nearest face
        per Gaussian) or a FLAME region name (closest face within that region).
        resolve_collisions pushes the accessory out of the head mesh first. Returns True on success.
        """
        if self.accessory is None:
            self._status("Load an accessory first")
            return False
        if self.accessory.binding is not None:
            self._status("Already bound (reload accessory to rebind)")
            return False

        avatar = self.avatar
        face_center = avatar.face_center
        if face_center is None or avatar.face_orien_mat is None or avatar.face_scaling is None:
            self._status("Avatar FLAME face properties not initialized; cannot bind.")
            return False
        device = face_center.device

        acc_xyz = self.accessory.get_xyz.detach().to(device)         # (N,3) world
        acc_rot = self.accessory.get_rotation.detach().to(device)    # (N,4) wxyz
        acc_scaling_log = self.accessory._scaling.detach().to(device)  # (N,3) log-scale
        N = acc_xyz.shape[0]

        if resolve_collisions:
            try:
                import optimize_accessory as _opt
                fcenters, fnormals, _ = _opt.compute_mesh_face_data(avatar)
                acc_xyz = _opt.resolve_mesh_collisions_rigid(
                    acc_xyz, fcenters, fnormals,
                    threshold=0.0, margin=0.001, num_iterations=10, verbose=False,
                )
            except Exception as exc:
                self._status(f"Collision resolution failed: {exc}")
                return False

        centroid = acc_xyz.mean(dim=0, keepdim=True)

        if anchor == "per-Gaussian":
            d = torch.cdist(acc_xyz.unsqueeze(0), face_center.unsqueeze(0)).squeeze(0)  # (N,F)
            binding = d.argmin(dim=1).to(torch.int32)
            n_used = int(torch.unique(binding).numel())
        else:
            if anchor == "closest":
                anchor_idx = int((face_center - centroid).norm(dim=-1).argmin().item())
            else:
                try:
                    region_fids = avatar.flame_model.mask.get_fid_by_region([anchor])
                except Exception as exc:
                    self._status(f"Region '{anchor}' lookup failed: {exc}")
                    return False
                if len(region_fids) == 0:
                    self._status(f"No FLAME faces in region '{anchor}'")
                    return False
                region_centers = face_center[region_fids]
                best_local = int((region_centers - centroid).norm(dim=-1).argmin().item())
                anchor_idx = int(region_fids[best_local].item() if hasattr(region_fids[best_local], "item")
                                 else region_fids[best_local])
            binding = torch.full((N,), anchor_idx, dtype=torch.int32, device=device)
            n_used = 1

        bl = binding.long()
        fc = avatar.face_center[bl]
        fo = avatar.face_orien_mat[bl]
        fs = avatar.face_scaling[bl]

        # world -> face-local, inverse of GaussianModel.get_xyz
        local_xyz = torch.bmm(fo.transpose(1, 2), ((acc_xyz - fc) / fs).unsqueeze(-1)).squeeze(-1)
        local_scaling = acc_scaling_log - torch.log(fs)          
        import roma
        fq = avatar.face_orien_quat[bl]                            # (N,4) wxyz

        def _wxyz_to_xyzw(q):
            return torch.cat([q[:, 1:], q[:, :1]], dim=-1)

        def _xyzw_to_wxyz(q):
            return torch.cat([q[:, -1:], q[:, :-1]], dim=-1)

        local_quat = _xyzw_to_wxyz(
            roma.quat_product(roma.quat_inverse(_wxyz_to_xyzw(fq)), _wxyz_to_xyzw(acc_rot))
        )


        self.accessory.face_center = avatar.face_center
        self.accessory.face_orien_mat = avatar.face_orien_mat
        self.accessory.face_orien_quat = avatar.face_orien_quat
        self.accessory.face_scaling = avatar.face_scaling
        self.accessory._xyz = torch.nn.Parameter(local_xyz.contiguous(), requires_grad=False)
        self.accessory._rotation = torch.nn.Parameter(local_quat.contiguous(), requires_grad=False)
        self.accessory._scaling = torch.nn.Parameter(local_scaling.contiguous(), requires_grad=False)
        self.accessory.binding = binding.contiguous()
        self.accessory.binding_counter = torch.zeros(face_center.shape[0], dtype=torch.int32, device=device)
        self.accessory.binding_counter.scatter_add_(0, bl, torch.ones(N, dtype=torch.int32, device=device))


        self.accessory_original_xyz = self.accessory.get_xyz.clone()
        self.accessory_original_rotation = self.accessory.get_rotation.clone()
        self.accessory_original_scaling = self.accessory.get_scaling.clone()
        self.accessory_transform.reset()
        if hasattr(self, "_update_transform_sliders"):
            self._update_transform_sliders()

        extra = ", collision-resolved" if resolve_collisions else ""
        self._status(f"Bound (anchor={anchor}, {n_used} face{'s' if n_used != 1 else ''}{extra}). "
                     "Transform baked; accessory now rides the head.")
        self.need_update = True
        return True

    def bind_and_reload(self, anchor: str = "closest", resolve_collisions: bool = False):
        """Bind the current accessory, keep it in the scene and free the slot for the next one. Writes no files."""
        if self.accessory is None:
            self._status("Load an accessory first")
            return

        if self.accessory.binding is None:
            if not self.bind_accessory(anchor=anchor, resolve_collisions=resolve_collisions):
                return

        self.committed_accessories.append(self.accessory)
        self.committed_labels.append(self._current_label or f"accessory_{len(self.committed_accessories)}")
        self.accessory = None
        self.accessory_path = None
        self._current_label = None
        self.accessory_original_xyz = None
        self.accessory_original_rotation = None
        self.accessory_original_scaling = None
        self.accessory_transform.reset()
        if hasattr(self, "_update_transform_sliders"):
            self._update_transform_sliders()
        self._refresh_committed_ui()

        n = len(self.committed_accessories)
        if dpg.does_item_exist("_accessory_status"):
            dpg.set_value("_accessory_status", "No accessory loaded — load the next one")
        self._status(f"Committed accessory #{n}; load the next one (Export Scene when done)")
        self.need_update = True

    def _unbind_model_to_world(self, model: GaussianModel):
        """Inverse of bind_accessory: store the model's current world geometry as a free, unbound accessory."""
        assert model.binding is not None, "model is not bound"
        with torch.no_grad():
            world_xyz = model.get_xyz.detach().clone()
            world_scaling = model.get_scaling.detach().clone()      # linear
            world_rot = model.get_rotation.detach().clone()          # wxyz
        model._xyz = torch.nn.Parameter(world_xyz.contiguous(), requires_grad=False)
        model._scaling = torch.nn.Parameter(torch.log(world_scaling).contiguous(), requires_grad=False)
        model._rotation = torch.nn.Parameter(world_rot.contiguous(), requires_grad=False)
        model.binding = None
        model.binding_counter = None

    def _set_editable_accessory(self, model: GaussianModel, label: str):
        """Install an unbound model as the single editable accessory and refresh the sliders."""
        assert model.binding is None, "_set_editable_accessory requires an unbound model"
        self.accessory = model
        self.accessory_path = None
        self._current_label = label
        # Store raw parameters (log-scale), as update_accessory_transform adds a log-space delta
        self.accessory_original_xyz = model._xyz.clone()
        self.accessory_original_rotation = model._rotation.clone()
        self.accessory_original_scaling = model._scaling.clone()
        self.accessory_transform.reset()
        if hasattr(self, "_update_transform_sliders"):
            self._update_transform_sliders()
        if dpg.does_item_exist("_accessory_status"):
            dpg.set_value("_accessory_status", f"Editable: {label} ({model._xyz.shape[0]} pts)")
        self.need_update = True

    def unbind_selected_committed(self):
        """Move the selected committed accessory back to the editable slot (one editable at a time)."""
        if self.accessory is not None:
            self._status("Only one editable accessory at a time — bind/commit the current one first")
            return
        if not self.committed_accessories:
            self._status("No committed accessories to unbind")
            return
        idx = self.selected_committed_idx
        if idx is None or not (0 <= idx < len(self.committed_accessories)):
            idx = len(self.committed_accessories) - 1
        model = self.committed_accessories.pop(idx)
        label = self.committed_labels.pop(idx)
        # Resolve against the current avatar before capturing world geometry
        if model.binding is not None:
            model.face_center = self.avatar.face_center
            model.face_orien_mat = self.avatar.face_orien_mat
            model.face_orien_quat = self.avatar.face_orien_quat
            model.face_scaling = self.avatar.face_scaling
            self._unbind_model_to_world(model)
        self._set_editable_accessory(model, label)
        self.selected_committed_idx = None
        self._refresh_committed_ui()
        self._status(f"Unbound '{label}' — now editable (rescale/rotate/translate enabled)")

    def _refresh_committed_ui(self):
        """Sync the committed-accessory listbox and count label."""
        n = len(self.committed_accessories)
        if dpg.does_item_exist("_committed_status"):
            dpg.set_value("_committed_status", f"Committed: {n}")
        if dpg.does_item_exist("_committed_listbox"):
            items = [f"[{i}] {lbl}" for i, lbl in enumerate(self.committed_labels)]
            dpg.configure_item("_committed_listbox", items=items)
            if self.selected_committed_idx is not None and 0 <= self.selected_committed_idx < n:
                dpg.set_value("_committed_listbox", items[self.selected_committed_idx])
            else:
                dpg.set_value("_committed_listbox", "")

    def _model_to_ply_dict(self, model: GaussianModel) -> dict:
        """Return a model's PLY vertex attributes as a name -> array dict, via its own save_ply."""
        from plyfile import PlyData
        tmp = self.cfg.save_folder / f"._tmp_export_{time.time_ns()}.ply"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        model.save_ply(str(tmp))
        try:
            data = PlyData.read(str(tmp))["vertex"].data
            return {name: np.asarray(data[name]) for name in data.dtype.names}
        finally:
            tmp.unlink(missing_ok=True)

    def export_scene(self, out_path: Optional[Path] = None, accessory_name: Optional[str] = None):
        """Merge the avatar and all bound accessories into one point_cloud.ply with is_accessory flags.

        By default writes <export_output_dir>/<accessory_name>/avatars/<subject>/point_cloud.ply,
        copies flame_param.npz alongside and renders a frontal preview to
        <export_output_dir>/<accessory_name>/renders/<subject>.png.
        """
        accs = list(self.committed_accessories)
        if self.accessory is not None and self.accessory.binding is not None:
            accs.append(self.accessory)
        if not accs:
            self._status("Nothing to export — Bind (& Reload) at least one accessory first")
            return

        sh_degree = self.cfg.sh_degree
        attr_list = ["x", "y", "z", "nx", "ny", "nz"]
        attr_list += [f"f_dc_{i}" for i in range(3)]
        attr_list += [f"f_rest_{i}" for i in range(3 * ((sh_degree + 1) ** 2 - 1))]
        attr_list += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
        attr_list += ["binding_0", "is_accessory"]

        avatar_data = self._model_to_ply_dict(self.avatar)
        acc_dicts = [self._model_to_ply_dict(a) for a in accs]

        n_avatar = len(avatar_data["x"])
        n_total = n_avatar + sum(len(d["x"]) for d in acc_dicts)
        combined = np.zeros(n_total, dtype=[(a, "f4") for a in attr_list])

        def _fill(dst_slice, src, is_acc):
            for attr in attr_list:
                if attr == "is_accessory":
                    combined[attr][dst_slice] = 1.0 if is_acc else 0.0
                elif attr in src:
                    combined[attr][dst_slice] = src[attr]

        _fill(slice(0, n_avatar), avatar_data, False)
        off = n_avatar
        for d in acc_dicts:
            m = len(d["x"])
            _fill(slice(off, off + m), d, True)
            off += m

        # Imported assets can store opacity exactly 0/1 (+/-inf logit); clamp to logit(1 - 1e-5).
        # Any other non-finite field is refused.
        op_cap = float(np.log((1 - 1e-5) / 1e-5))
        op = combined["opacity"]
        n_inf = int((~np.isfinite(op)).sum())
        if n_inf:
            op[np.isposinf(op)] = op_cap
            op[np.isneginf(op) | np.isnan(op)] = -op_cap
            print(f"[export] clamped {n_inf} non-finite opacity logits to +/-{op_cap:.2f}")
        bad = [a for a in attr_list if not np.isfinite(combined[a]).all()]
        if bad:
            self._status(f"Export refused: non-finite values in {bad}")
            raise ValueError(f"Export refused: non-finite values in {bad}")

        subject = self.avatar_dir.name if self.avatar_dir else "avatar"
        name = accessory_name or self.cfg.accessory_name

        if out_path is None:
            out_dir = self.cfg.export_output_dir / name / "avatars" / subject
            out_path = out_dir / "point_cloud.ply"
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        from plyfile import PlyData, PlyElement
        PlyData([PlyElement.describe(combined, "vertex")]).write(str(out_path))

        # flame_param.npz alongside makes the output dir usable as an avatar_dir
        flame_src = self.avatar_dir / "flame_param.npz"
        if flame_src.is_file():
            import shutil
            shutil.copy(flame_src, out_path.parent / "flame_param.npz")

        msg = f"Exported scene: {n_avatar} avatar + {n_total - n_avatar} accessory pts"
        print(f"{msg} -> {out_path}")
        self._status(msg)

        try:
            from kent.rendering.camera import render_frontal
            renders_dir = self.cfg.export_output_dir / name / "renders"
            frontal_path = render_frontal(out_path, renders_dir / f"{subject}.png")
            print(f"Frontal render saved to: {frontal_path}")
        except Exception as exc:
            print(f"Frontal render failed (non-fatal): {exc}")

    def refresh_stat(self):
        if self.last_time_fresh is not None:
            elapsed = time.time() - self.last_time_fresh
            fps = 1 / elapsed if elapsed > 0 else 0
            dpg.set_value("_log_fps", f"{int(fps):<4d}")
        self.last_time_fresh = time.time()

    def define_gui(self):
        super().define_gui()

        with dpg.window(label="Render Options", tag="_render_window", autosize=True, pos=(0, 0)):
            with dpg.group(horizontal=True):
                dpg.add_text("FPS:")
                dpg.add_text("0   ", tag="_log_fps")

            if hasattr(self, 'avatar') and self.avatar is not None:
                dpg.add_text(f"Avatar: {self.avatar._xyz.shape[0]} points")

            avatar_name = self.avatar_dir.name if self.avatar_dir else "—"
            dpg.add_text(avatar_name, tag="_avatar_status")

            def callback_select_avatar(sender, app_data):
                self.reload_avatar(Path(self.cfg.avatars_dir) / app_data)

            dpg.add_combo(self.available_subjects, label="Avatar", default_value=avatar_name,
                         callback=callback_select_avatar, tag="_combo_avatar", width=120)

            def callback_load_avatar_dir(sender, app_data):
                new_dir = Path(app_data["file_path_name"])
                self.reload_avatar(new_dir)

            with dpg.file_dialog(directory_selector=True, show=False,
                                 callback=callback_load_avatar_dir,
                                 tag="_avatar_dir_dialog", width=500, height=400):
                pass

            def callback_open_avatar_dir_dialog(sender, app_data):
                dpg.show_item("_avatar_dir_dialog")

            dpg.add_button(label="Load New Avatar (other dir)", callback=callback_open_avatar_dir_dialog)

            dpg.add_separator()
            dpg.add_text("Visibility")

            def callback_show_avatar(sender, app_data):
                self.show_avatar = app_data
                self.need_update = True
            dpg.add_checkbox(label="Show Avatar", default_value=True, callback=callback_show_avatar, tag="_checkbox_show_avatar")

            def callback_show_accessory(sender, app_data):
                self.show_accessory = app_data
                self.need_update = True
            dpg.add_checkbox(label="Show Accessory", default_value=True, callback=callback_show_accessory, tag="_checkbox_show_accessory")

            def callback_set_scaling_modifier(sender, app_data):
                self.need_update = True
            dpg.add_slider_float(label="Scale modifier", min_value=0, max_value=1, format="%.2f", width=200, default_value=1, callback=callback_set_scaling_modifier, tag="_slider_scaling_modifier")

        with dpg.window(label="Accessory Controls", tag="_accessory_window", autosize=True, pos=(0, self.H // 2)):
            def callback_load_accessory(sender, app_data):
                dpg.show_item("_file_dialog")

            with dpg.file_dialog(directory_selector=False, show=False, callback=self._file_dialog_callback,
                                 tag="_file_dialog", width=500, height=400):
                dpg.add_file_extension(".ply", color=(0, 255, 0, 255), custom_text="[PLY]")

            dpg.add_button(label="Load Accessory", callback=callback_load_accessory)
            dpg.add_text("No accessory loaded", tag="_accessory_status")

            dpg.add_separator()
            dpg.add_text("Transform Controls")

            dpg.add_text("Translation")
            def callback_translate(sender, app_data):
                axis = sender.split('_')[-1]
                idx = {'x': 0, 'y': 1, 'z': 2}[axis]
                self.accessory_transform.translation[idx] = app_data
                self.update_accessory_transform()

            with dpg.group(horizontal=True):
                dpg.add_drag_float(label="X", min_value=-1.0, max_value=1.0, format="%.4f", width=150, default_value=0, callback=callback_translate, tag="_slider_translate_x", speed=0.0005, clamped=True)
                dpg.add_drag_float(label="Y", min_value=-1.0, max_value=1.0, format="%.4f", width=150, default_value=0, callback=callback_translate, tag="_slider_translate_y", speed=0.0005, clamped=True)
                dpg.add_drag_float(label="Z", min_value=-1.0, max_value=1.0, format="%.4f", width=150, default_value=0, callback=callback_translate, tag="_slider_translate_z", speed=0.0005, clamped=True)

            dpg.add_text("Rotation (degrees)")
            def callback_rotate(sender, app_data):
                axis = sender.split('_')[-1]
                idx = {'x': 0, 'y': 1, 'z': 2}[axis]
                self.accessory_transform.rotation_euler[idx] = app_data
                self.update_accessory_transform()

            with dpg.group(horizontal=True):
                dpg.add_drag_float(label="Rx", min_value=-180, max_value=180, format="%.1f", width=150, default_value=0, callback=callback_rotate, tag="_slider_rotate_x", speed=0.1, clamped=True)
                dpg.add_drag_float(label="Ry", min_value=-180, max_value=180, format="%.1f", width=150, default_value=0, callback=callback_rotate, tag="_slider_rotate_y", speed=0.1, clamped=True)
                dpg.add_drag_float(label="Rz", min_value=-180, max_value=180, format="%.1f", width=150, default_value=0, callback=callback_rotate, tag="_slider_rotate_z", speed=0.1, clamped=True)

            dpg.add_text("Scale")
            def callback_uniform_scale(sender, app_data):
                self.accessory_transform.uniform_scale = app_data
                self.update_accessory_transform()
            dpg.add_drag_float(label="Uniform", min_value=0.01, max_value=5.0, format="%.3f", width=200, default_value=1.0, callback=callback_uniform_scale, tag="_slider_uniform_scale", speed=0.002, clamped=True)

            def callback_scale(sender, app_data):
                axis = sender.split('_')[-1]
                idx = {'x': 0, 'y': 1, 'z': 2}[axis]
                self.accessory_transform.scale[idx] = app_data
                self.update_accessory_transform()

            with dpg.group(horizontal=True):
                dpg.add_drag_float(label="Sx", min_value=0.1, max_value=3.0, format="%.3f", width=150, default_value=1.0, callback=callback_scale, tag="_slider_scale_x", speed=0.001, clamped=True)
                dpg.add_drag_float(label="Sy", min_value=0.1, max_value=3.0, format="%.3f", width=150, default_value=1.0, callback=callback_scale, tag="_slider_scale_y", speed=0.001, clamped=True)
                dpg.add_drag_float(label="Sz", min_value=0.1, max_value=3.0, format="%.3f", width=150, default_value=1.0, callback=callback_scale, tag="_slider_scale_z", speed=0.001, clamped=True)

            dpg.add_separator()

            def callback_reset_transform(sender, app_data):
                self.accessory_transform.reset()
                self._update_transform_sliders()
                self.update_accessory_transform()
            dpg.add_button(label="Reset Transform", callback=callback_reset_transform)

            dpg.add_separator()

            dpg.add_text("Transform I/O")

            def callback_save_transform(sender, app_data):
                if self.accessory_path is None:
                    dpg.set_value("_save_status", "Load accessory first")
                    return
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                original_name = self.accessory_path.stem if self.accessory_path else "accessory"
                json_path = self.cfg.save_folder / f"{original_name}_transform_{timestamp}.json"
                json_path.parent.mkdir(parents=True, exist_ok=True)
                self.accessory_transform.save_json(json_path)
                dpg.set_value("_save_status", f"Transform saved: {json_path.name}")

            def callback_load_transform(sender, app_data):
                dpg.show_item("_transform_file_dialog")

            with dpg.file_dialog(directory_selector=False, show=False, callback=self._transform_file_dialog_callback,
                                 tag="_transform_file_dialog", width=500, height=400):
                dpg.add_file_extension(".json", color=(0, 200, 255, 255), custom_text="[JSON]")

            with dpg.group(horizontal=True):
                dpg.add_button(label="Save Transform", callback=callback_save_transform)
                dpg.add_button(label="Load Transform", callback=callback_load_transform)

            dpg.add_separator()

            def callback_save_accessory(sender, app_data):
                if self.accessory is None:
                    dpg.set_value("_save_status", "No accessory loaded")
                    return
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                original_name = self.accessory_path.stem if self.accessory_path else "accessory"
                save_path = self.cfg.save_folder / f"{original_name}_aligned_{timestamp}.ply"
                self.save_accessory(save_path)
                json_path = save_path.with_suffix('.json')
                self.accessory_transform.save_json(json_path)
                dpg.set_value("_save_status", f"Saved: {save_path.name}")

            dpg.add_button(label="Save Aligned Accessory", callback=callback_save_accessory)

            dpg.add_separator()
            dpg.add_text("FLAME Binding & Export")

            _anchor_options = ["closest", "per-Gaussian",
                               "nose", "forehead", "face", "eye_region", "lips",
                               "right_eye_region", "left_eye_region",
                               "right_ear", "left_ear", "neck", "scalp"]
            dpg.add_combo(_anchor_options, label="Anchor",
                          default_value="closest", tag="_combo_anchor_region", width=160)
            dpg.add_checkbox(label="Resolve collisions (push out of head mesh)",
                             default_value=False, tag="_checkbox_resolve_collisions")

            def callback_bind(sender, app_data):
                self.bind_accessory(
                    anchor=dpg.get_value("_combo_anchor_region"),
                    resolve_collisions=dpg.get_value("_checkbox_resolve_collisions"),
                )

            def callback_bind_reload(sender, app_data):
                self.bind_and_reload(
                    anchor=dpg.get_value("_combo_anchor_region"),
                    resolve_collisions=dpg.get_value("_checkbox_resolve_collisions"),
                )

            dpg.add_input_text(label="Accessory name", default_value=self.cfg.accessory_name,
                               tag="_input_accessory_name", width=160)

            def callback_export_scene(sender, app_data):
                self.export_scene(accessory_name=dpg.get_value("_input_accessory_name"))

            with dpg.group(horizontal=True):
                dpg.add_button(label="Bind", callback=callback_bind)
                dpg.add_button(label="Bind & Reload", callback=callback_bind_reload)
            dpg.add_button(label="Export Scene (avatar + accessories)", callback=callback_export_scene)
            dpg.add_text("", tag="_bind_status")
            dpg.add_text("Committed: 0", tag="_committed_status")

            def callback_select_committed(sender, app_data):
                # app_data is "[i] label"
                try:
                    self.selected_committed_idx = int(str(app_data).split("]")[0].lstrip("["))
                except (ValueError, IndexError):
                    self.selected_committed_idx = None

            def callback_unbind_selected(sender, app_data):
                self.unbind_selected_committed()

            dpg.add_listbox([], tag="_committed_listbox", num_items=4, width=220,
                            callback=callback_select_committed)
            dpg.add_button(label="Unbind selected (re-edit)", callback=callback_unbind_selected)
            dpg.add_text("", tag="_save_status")

    def _file_dialog_callback(self, sender, app_data):
        """Load the accessory PLY chosen in the file dialog."""
        if app_data['file_name']:
            file_path = Path(app_data['file_path_name'])
            self.load_accessory(file_path)
            assert self.accessory is not None
            dpg.set_value("_accessory_status", f"Loaded: {file_path.name} ({self.accessory._xyz.shape[0]} pts)")
            self._update_transform_sliders()

    def _transform_file_dialog_callback(self, sender, app_data):
        """Load the transform JSON chosen in the file dialog."""
        if app_data['file_name']:
            file_path = Path(app_data['file_path_name'])
            try:
                self.accessory_transform.load_json(file_path)
                self._update_transform_sliders()
                self.update_accessory_transform()
                dpg.set_value("_save_status", f"Transform loaded: {file_path.name}")
            except Exception as e:
                dpg.set_value("_save_status", f"Error: {e}")

    def _update_transform_sliders(self):
        """Set slider values from the current transform."""
        t = self.accessory_transform
        dpg.set_value("_slider_translate_x", t.translation[0])
        dpg.set_value("_slider_translate_y", t.translation[1])
        dpg.set_value("_slider_translate_z", t.translation[2])
        dpg.set_value("_slider_rotate_x", t.rotation_euler[0])
        dpg.set_value("_slider_rotate_y", t.rotation_euler[1])
        dpg.set_value("_slider_rotate_z", t.rotation_euler[2])
        dpg.set_value("_slider_uniform_scale", t.uniform_scale)
        dpg.set_value("_slider_scale_x", t.scale[0])
        dpg.set_value("_slider_scale_y", t.scale[1])
        dpg.set_value("_slider_scale_z", t.scale[2])

    def register_callbacks(self):
        super().register_callbacks()

        # (tag, step per scroll tick / arrow key press)
        self._transform_controls = [
            ("_slider_translate_x", 0.001),
            ("_slider_translate_y", 0.001),
            ("_slider_translate_z", 0.001),
            ("_slider_rotate_x",    0.5),
            ("_slider_rotate_y",    0.5),
            ("_slider_rotate_z",    0.5),
            ("_slider_uniform_scale", 0.005),
            ("_slider_scale_x",     0.002),
            ("_slider_scale_y",     0.002),
            ("_slider_scale_z",     0.002),
        ]

        def _nudge_hovered(delta: float) -> bool:
            for tag, step in self._transform_controls:
                if dpg.does_item_exist(tag) and dpg.get_item_state(tag).get("hovered", False):
                    new_val = dpg.get_value(tag) + delta * step
                    dpg.set_value(tag, new_val)
                    cb = dpg.get_item_configuration(tag).get("callback")
                    if cb:
                        cb(tag, new_val)
                    return True
            return False

        def callback_transform_scroll(sender, app_data):
            _nudge_hovered(float(app_data))

        def callback_arrow_up(sender, app_data):
            _nudge_hovered(1.0)

        def callback_arrow_down(sender, app_data):
            _nudge_hovered(-1.0)

        with dpg.handler_registry():
            dpg.add_mouse_wheel_handler(callback=callback_transform_scroll)
            dpg.add_key_press_handler(dpg.mvKey_Up, callback=callback_arrow_up)
            dpg.add_key_press_handler(dpg.mvKey_Down, callback=callback_arrow_down)

    def prepare_camera(self):
        @dataclass
        class Cam:
            FoVx = float(np.radians(self.cam.fovx))
            FoVy = float(np.radians(self.cam.fovy))
            image_height = self.cam.image_height
            image_width = self.cam.image_width
            world_view_transform = torch.tensor(self.cam.world_view_transform).float().cuda().T
            full_proj_transform = torch.tensor(self.cam.full_proj_transform).float().cuda().T
            camera_center = torch.tensor(self.cam.pose[:3, 3]).cuda()
        return Cam

    @torch.no_grad()
    def run(self):
        print("Running Accessory Aligner...")

        while dpg.is_dearpygui_running():
            if self.need_update:
                cam = self.prepare_camera()
                bg_color = torch.tensor(self.cfg.background_color).cuda()
                scaling_modifier = dpg.get_value("_slider_scaling_modifier")

                models_to_render = []
                if self.show_avatar:
                    models_to_render.append(self.avatar)
                if self.show_accessory:
                    models_to_render.extend(self.committed_accessories)
                    if self.accessory is not None:
                        models_to_render.append(self.accessory)

                if len(models_to_render) > 1:
                    combined = CombinedGaussianModel(models_to_render)
                    rgb = render(
                        cam,
                        cast(GaussianModel, combined),
                        self.cfg.pipeline,
                        bg_color,
                        scaling_modifier=scaling_modifier,
                    )["render"]
                elif len(models_to_render) == 1:
                    rgb = render(cam, models_to_render[0], self.cfg.pipeline, bg_color, scaling_modifier=scaling_modifier)["render"]
                else:
                    rgb = torch.ones(3, self.H, self.W).cuda() * torch.tensor(self.cfg.background_color).cuda().view(3, 1, 1)

                rgb = rgb.permute(1, 2, 0).contiguous()
                self.render_buffer = rgb.cpu().numpy()

                if self.render_buffer.shape[0] != self.H or self.render_buffer.shape[1] != self.W:
                    continue

                dpg.set_value("_texture", self.render_buffer)

                self.refresh_stat()
                self.need_update = False

            dpg.render_dearpygui_frame()


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    aligner = AccessoryAligner(cfg)
    aligner.run()
