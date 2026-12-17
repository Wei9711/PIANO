"""Static graph construction utilities for AdaPI-GODE.

For radar / grid inputs we use a KNN graph on the (h, w) lattice of the
encoder feature map; for irregular sensor graphs (traffic, brain, etc.)
a precomputed adjacency can be loaded directly.

The returned adjacency is **always** the symmetrically normalised matrix

    Atilde = D^{-1/2} (A + I) D^{-1/2}

so that ||Atilde||_2 <= 1 (used in Theorem 1 of the research plan).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def grid_knn_edges(H: int, W: int, K: int, device: torch.device) -> torch.Tensor:
    """KNN edges on a (H, W) grid using Euclidean distance.

    Returns a ``[2, E]`` LongTensor edge_index in row-major node ordering.
    """
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([ys.reshape(-1), xs.reshape(-1)], dim=1)
    num_nodes = coords.size(0)

    dist = torch.cdist(coords, coords)
    dist.fill_diagonal_(float("inf"))
    k_eff = min(K, num_nodes - 1)
    knn = torch.topk(dist, k=k_eff, largest=False, dim=1).indices  # [N, K]

    src = (
        torch.arange(num_nodes, device=device)
        .unsqueeze(1)
        .expand_as(knn)
        .reshape(-1)
    )
    dst = knn.reshape(-1)
    return torch.stack([src, dst], dim=0).long()


def _to_sym_normalised(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Convert an edge_index into a symmetrically normalised sparse adjacency.

    Adds self-loops (A + I), symmetrises (A <- max(A, A^T) in {0,1}), then
    computes ``D^{-1/2} (A+I) D^{-1/2}`` and returns a ``[N, N]`` COO sparse
    tensor with float values.
    """
    device = edge_index.device

    # Symmetrise by collecting both directions
    src, dst = edge_index[0], edge_index[1]
    src_sym = torch.cat([src, dst], dim=0)
    dst_sym = torch.cat([dst, src], dim=0)

    # Add self-loops (every node)
    self_idx = torch.arange(num_nodes, device=device)
    src_sym = torch.cat([src_sym, self_idx], dim=0)
    dst_sym = torch.cat([dst_sym, self_idx], dim=0)

    edge_combined = torch.stack([src_sym, dst_sym], dim=0).long()

    # Deduplicate: encode (u, v) -> u * N + v, take unique (int64 for |V|~1e6).
    n64 = torch.tensor(num_nodes, device=device, dtype=torch.long)
    keys = edge_combined[0] * n64 + edge_combined[1]
    keys, _ = torch.unique(keys, return_inverse=True)
    src_uniq = keys // n64
    dst_uniq = keys % n64

    vals = torch.ones(src_uniq.size(0), device=device, dtype=torch.float32)

    # Degree from this combined unweighted graph
    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.scatter_add_(0, src_uniq, vals)
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)

    norm_vals = deg_inv_sqrt[src_uniq] * vals * deg_inv_sqrt[dst_uniq]

    a_sparse = torch.sparse_coo_tensor(
        indices=torch.stack([src_uniq, dst_uniq], dim=0),
        values=norm_vals,
        size=(num_nodes, num_nodes),
    ).coalesce()
    return a_sparse


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def build_grid_adjacency(
    H: int,
    W: int,
    K: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning ``(edge_index, A_norm_sparse)``.

    A_norm_sparse is the symmetrically normalised adjacency with self-loops,
    of shape ``[N, N]`` and ``coalesced``.
    """
    edge_index = grid_knn_edges(H, W, K, device)
    a_sparse = _to_sym_normalised(edge_index, num_nodes=H * W)
    return edge_index, a_sparse


def build_adjacency_from_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Build a normalised sparse adjacency from a generic edge_index."""
    return _to_sym_normalised(edge_index, num_nodes=num_nodes)


__all__ = [
    "grid_knn_edges",
    "build_grid_adjacency",
    "build_adjacency_from_edges",
]
