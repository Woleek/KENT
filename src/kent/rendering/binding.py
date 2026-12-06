"""Soft FLAME face binding and k-NN graph utilities for accessory Gaussians."""

import torch
import torch.nn as nn


def _knn_directed_edges(xyz: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Directed k-NN edges `(rows, cols)` over Gaussian centers, self-loops removed; `cols[e]` is a k-NN of `rows[e]`."""
    N = xyz.shape[0]
    device = xyz.device
    k_eff = min(k + 1, N)  # +1 because the nearest neighbor is self

    # Chunked to bound memory.
    nn_chunks = []
    chunk = 512
    for start in range(0, N, chunk):
        d = torch.cdist(xyz[start : start + chunk], xyz)  # (c, N)
        nn_chunks.append(d.topk(k_eff, dim=1, largest=False).indices)  # (c, k_eff)
    nn_idx = torch.cat(nn_chunks, dim=0)  # (N, k_eff), includes self

    rows = torch.arange(N, device=device).unsqueeze(1).expand(-1, k_eff).reshape(-1)
    cols = nn_idx.reshape(-1)
    keep = rows != cols  # drop self-loops
    return rows[keep], cols[keep]


def build_gaussian_knn_laplacian(xyz: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Random-walk graph Laplacian L_rw = I - D^{-1} A of the symmetric k-NN graph, as a coalesced sparse COO (N, N).

    A diffusion step `g - a * L_rw @ g` blends each row with its neighbor average and leaves uniform signals unchanged.
    """
    N = xyz.shape[0]
    device = xyz.device
    rows, cols = _knn_directed_edges(xyz, k)

    src = torch.cat([rows, cols])
    dst = torch.cat([cols, rows])
    edges = torch.stack([src, dst])  # (2, E)
    A = torch.sparse_coo_tensor(
        edges, torch.ones(edges.shape[1], device=device), (N, N)
    ).coalesce()

    ai, av = A.indices(), A.values()
    deg = torch.zeros(N, device=device).scatter_add_(0, ai[0], av)
    dinv = torch.where(deg > 0, deg.reciprocal(), torch.zeros_like(deg))
    av_rw = av * dinv[ai[0]]  # row-stochastic adjacency D^{-1} A (neighbor averaging)

    # L_rw = I - D^{-1}A: diagonal (+1) concatenated with -D^{-1}A.
    diag_idx = torch.arange(N, device=device).unsqueeze(0).repeat(2, 1)
    li = torch.cat([diag_idx, ai], dim=1)
    lv = torch.cat([torch.ones(N, device=device), -av_rw])
    return torch.sparse_coo_tensor(li, lv, (N, N)).coalesce()


def build_gaussian_knn_edges(xyz: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Undirected edge index (2, E), each edge once with i < j, over the same k-NN graph as the Laplacian.

    Returns shape (2, 0) when there are no edges.
    """
    rows, cols = _knn_directed_edges(xyz, k)
    if rows.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=xyz.device)
    # Canonicalize each edge as (lo, hi) and drop duplicates.
    lo = torch.minimum(rows, cols)
    hi = torch.maximum(rows, cols)
    undirected = torch.unique(torch.stack([lo, hi], dim=1), dim=0)  # (E, 2), sorted unique
    return undirected.t().contiguous()  # (2, E)


def smooth_grad_over_graph(
    grad: torch.Tensor,
    laplacian: torch.Tensor,
    alpha: float,
    steps: int,
    renorm: bool = True,
) -> torch.Tensor:
    """Smooth a per-Gaussian gradient (N, ...) by `steps` graph diffusion steps `g <- g - alpha * L @ g`.

    With `renorm`, the result is rescaled to the input L2 norm.
    """
    if steps <= 0:
        return grad
    g = grad.reshape(grad.shape[0], -1)
    orig_norm = torch.linalg.vector_norm(g)
    for _ in range(steps):
        g = g - alpha * torch.sparse.mm(laplacian, g)
    if renorm and orig_norm > 0:
        new_norm = torch.linalg.vector_norm(g)
        if new_norm > 0:
            g = g * (orig_norm / new_norm)
    return g.reshape(grad.shape)


def find_k_nearest_faces(
    face_centers: torch.Tensor,
    binding: torch.Tensor,
    accessory_mask: torch.Tensor,
    k: int = 8,
) -> torch.Tensor:
    """For each accessory Gaussian, find the K nearest FLAME faces to its bound face.

    Args:
        face_centers: (F, 3) FLAME face centroids
        binding: (N,) face index per Gaussian
        accessory_mask: (N,) boolean mask of accessory Gaussians
        k: number of neighbor faces

    Returns:
        (N_acc, K) face indices; the first column is the current binding.
    """
    acc_bindings = binding[accessory_mask].long()  # (N_acc,)
    acc_face_centers = face_centers[acc_bindings]  # (N_acc, 3)

    dists = torch.cdist(acc_face_centers.unsqueeze(0), face_centers.unsqueeze(0)).squeeze(0)

    _, topk_indices = dists.topk(k, dim=1, largest=False)  # (N_acc, K)

    # Guarantee the current binding is present, then move it to column 0.
    current = acc_bindings.unsqueeze(1)  # (N_acc, 1)
    is_present = (topk_indices == current).any(dim=1)  # (N_acc,)
    topk_indices[~is_present, -1] = acc_bindings[~is_present]

    for i in range(topk_indices.shape[0]):
        match_idx = (topk_indices[i] == acc_bindings[i]).nonzero(as_tuple=True)[0][0]
        if match_idx != 0:
            topk_indices[i, match_idx] = topk_indices[i, 0]
            topk_indices[i, 0] = acc_bindings[i]

    return topk_indices


class SoftBinding(nn.Module):
    """Learnable softmax weights over the K neighbor faces of each accessory Gaussian.

    The effective position is the weighted combination of the Gaussian's position under each face's transform.
    """

    def __init__(
        self,
        gaussians,
        accessory_mask: torch.Tensor,
        k_neighbors: int = 8,
    ):
        super().__init__()
        self.accessory_mask = accessory_mask
        self.k = k_neighbors

        face_centers = gaussians.face_center  # (F, 3)
        binding = gaussians.binding  # (N,)

        self.neighbor_indices = find_k_nearest_faces(
            face_centers, binding, accessory_mask, k=k_neighbors
        )  # (N_acc, K)

        # Start concentrated on the current binding (index 0).
        init_logits = torch.zeros(self.neighbor_indices.shape[0], k_neighbors, device=face_centers.device)
        init_logits[:, 0] = 5.0
        self.weights = nn.Parameter(init_logits)

    def get_effective_positions(self, gaussians) -> torch.Tensor:
        """Return the (N_acc, 3) softmax-weighted world-space positions of the accessory Gaussians."""
        probs = torch.softmax(self.weights, dim=-1)  # (N_acc, K)

        acc_xyz_local = gaussians._xyz[self.accessory_mask]  # (N_acc, 3)

        flat_neighbors = self.neighbor_indices.reshape(-1)  # (N_acc * K,)

        face_orien = gaussians.face_orien_mat[flat_neighbors]  # (N_acc*K, 3, 3)
        face_scale = gaussians.face_scaling[flat_neighbors]  # (N_acc*K, 3) or (N_acc*K, 1)
        face_center = gaussians.face_center[flat_neighbors]  # (N_acc*K, 3)

        n_acc = acc_xyz_local.shape[0]

        xyz_expanded = acc_xyz_local.unsqueeze(1).expand(-1, self.k, -1).reshape(-1, 3)

        # pos_k = orien_k @ local_xyz * scale_k + center_k
        transformed = torch.bmm(face_orien, xyz_expanded.unsqueeze(-1)).squeeze(-1)
        transformed = transformed * face_scale + face_center  # (N_acc*K, 3)

        transformed = transformed.reshape(n_acc, self.k, 3)

        effective_pos = (probs.unsqueeze(-1) * transformed).sum(dim=1)

        return effective_pos

    def get_hard_binding(self) -> torch.Tensor:
        """Return (N_acc,) face indices of the highest-weight neighbor (for PLY output)."""
        best = self.weights.argmax(dim=-1)  # (N_acc,)
        return self.neighbor_indices[torch.arange(best.shape[0], device=best.device), best]
