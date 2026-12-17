"""Core operators for PIANO (Path-Integral Adaptive Neural ODE).

This module implements:

  1. ``PathIntegralOperator`` - the state-adaptive multi-hop graph operator

        M_theta(t) = sum_{k=0..L} alpha_k(H(t), t) * Atilde^k

     where Atilde is the symmetrically normalised adjacency.  We never
     instantiate the dense M matrix; instead we evaluate ``M_theta(t) H`` with
     the nested Horner recursion (Algorithm 1 in the paper)

        P_L = alpha_L H,   P_k = alpha_k H + Atilde P_{k+1},   M_theta H = P_0,

     so that each step is a single sparse-dense product (SpMM) and the whole
     operator costs O(L * |E| * D) instead of O(L * N^2 * D).

  2. ``StateAdaptiveAttention`` - the path-weight generator

        alpha(t) = softmax(MLP(READOUT(H(t))))    in R^{L+1}.

  3. ``CentralityGate`` - the differentiable subgraph-centrality gate

        c_i(t) = sum_k alpha_k(t) * (Atilde^k)_{ii}
        gamma_i(t) = sigmoid(a * c_i(t) + b * ||h_i(t)||_2)

     The diagonals diag(Atilde^k) are static and computed once per graph.

The operators are written so that an upstream ODE driver can pass a batched
hidden state ``H`` of shape ``[B, N, D]`` and receive ``dH/dt`` of the same
shape using a single shared sparse adjacency.

References
----------
- PAN (Ma et al., ICML 2020): Path Integral GNN, fixed Boltzmann weights.
- GPR-GNN (Chien et al., ICLR 2021): learns global alpha_k (state-independent).
- APPNP / SIGN: also polynomial filters with fixed coefficients.
- PIANO differs by (a) state-adaptive alpha and (b) continuous-time evolution.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def _spmm_batched(a_sparse: torch.Tensor, x_bnd: torch.Tensor) -> torch.Tensor:
    """Sparse-dense multiplication broadcast over the batch axis.

    Args:
        a_sparse: ``[N, N]`` sparse COO tensor (symmetric, normalised).
        x_bnd:    ``[B, N, D]`` dense tensor.

    Returns:
        ``A @ X`` as a ``[B, N, D]`` dense tensor, computed in a single SpMM
        by flattening the batch and feature dims into one ``[N, B*D]`` matrix.
    """
    if x_bnd.dim() != 3:
        raise ValueError(f"Expected H of shape [B, N, D], got {tuple(x_bnd.shape)}")
    B, N, D = x_bnd.shape
    x_flat = x_bnd.permute(1, 0, 2).reshape(N, B * D).contiguous()
    out = torch.sparse.mm(a_sparse, x_flat)
    return out.reshape(N, B, D).permute(1, 0, 2).contiguous()


class PathIntegralOperator(nn.Module):
    """State-adaptive polynomial graph filter (the path-integral operator)."""

    def __init__(self, max_order: int):
        super().__init__()
        if max_order < 0:
            raise ValueError("max_order must be non-negative")
        self.max_order = max_order

    def forward(
        self, h: torch.Tensor, a_sparse: torch.Tensor, alpha: torch.Tensor
    ) -> torch.Tensor:
        if alpha.dim() != 2 or alpha.size(1) != self.max_order + 1:
            raise ValueError(
                f"alpha must be [B, L+1] with L={self.max_order}; got {tuple(alpha.shape)}"
            )
        L = self.max_order
        p = alpha[:, L : L + 1, None] * h
        for k in range(L - 1, -1, -1):
            p = alpha[:, k : k + 1, None] * h + _spmm_batched(a_sparse, p)
        return p


class StateAdaptiveAttention(nn.Module):
    """Computes alpha(t) = softmax(MLP(READOUT(H(t))))."""

    def __init__(
        self,
        latent_dim: int,
        max_order: int,
        hidden_dim: int = 64,
        readout: str = "mean",
        alpha_mode: str = "ht",
    ):
        super().__init__()
        if readout not in {"mean", "sum", "max"}:
            raise ValueError(f"Unsupported readout: {readout}")
        if alpha_mode not in {"ht", "h", "t"}:
            raise ValueError(f"Unsupported alpha_mode: {alpha_mode}")
        self.readout = readout
        self.max_order = max_order
        self.alpha_mode = alpha_mode
        in_dim = {"ht": latent_dim + 1, "h": latent_dim, "t": 1}[alpha_mode]
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_order + 1),
        )

    def forward(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        pool_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if h.dim() != 3:
            raise ValueError(f"Expected H of shape [B, N, D], got {tuple(h.shape)}")
        if pool_mask is None:
            if self.readout == "mean":
                pooled = h.mean(dim=1)
            elif self.readout == "sum":
                pooled = h.sum(dim=1)
            else:
                pooled = h.amax(dim=1)
        else:
            w = pool_mask.to(device=h.device, dtype=h.dtype)
            if w.dim() == 1:
                w = w.view(1, -1)
            if w.shape[-1] != h.size(1):
                raise ValueError(f"pool_mask N={w.shape[-1]} != H N={h.size(1)}")
            w = w.unsqueeze(-1)
            if self.readout == "max":
                fill = torch.finfo(h.dtype).min
                pooled = h.masked_fill(w <= 0, fill).amax(dim=1)
            else:
                pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        t_emb = t.detach().to(h).expand(pooled.size(0), 1)
        if self.alpha_mode == "ht":
            feat = torch.cat([pooled, t_emb], dim=-1)
        elif self.alpha_mode == "h":
            feat = pooled
        else:
            feat = t_emb
        logits = self.mlp(feat)
        return torch.softmax(logits, dim=-1)


_GATE_MODES = {"full", "feature_only", "structure_only", "off", "shuffle_c"}


class CentralityGate(nn.Module):
    """Smooth structural gate based on the diagonal of the path-integral op.

    ``gate_mode`` mirrors the Springs/particles ablation:
      full | structure_only | feature_only | shuffle_c | off
    """

    def __init__(self, latent_dim: int, max_order: int, gate_mode: str = "full"):
        super().__init__()
        self.max_order = max_order
        self.latent_dim = latent_dim
        gm = str(gate_mode).lower()
        if gm not in _GATE_MODES:
            raise ValueError(f"gate_mode must be one of {sorted(_GATE_MODES)}, got {gate_mode!r}")
        self.gate_mode = gm
        self._needs_c = gm in {"full", "structure_only", "shuffle_c"}
        self._needs_h = gm in {"full", "feature_only", "shuffle_c"}
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        # Keep a/b registered for checkpoint shape stability; zero unused terms.
        if gm == "feature_only":
            self.a.requires_grad_(False)
            self.a.data.zero_()
        elif gm == "structure_only":
            self.b.requires_grad_(False)
            self.b.data.zero_()
        self.register_buffer(
            "diag_powers", torch.zeros(max_order + 1, 1), persistent=False
        )
        self._initialised = False
        self.c_perm: Optional[torch.Tensor] = None

    def set_graph_diag(self, diag_powers: torch.Tensor) -> None:
        if diag_powers.dim() != 2 or diag_powers.size(0) != self.max_order + 1:
            raise ValueError(
                f"diag_powers must be [L+1, N] with L={self.max_order}; got {tuple(diag_powers.shape)}"
            )
        self.diag_powers = diag_powers
        self._initialised = True

    def set_c_perm(self, c_perm: Optional[torch.Tensor]) -> None:
        self.c_perm = c_perm

    def forward(self, h: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        if self.gate_mode == "off":
            return torch.ones(h.size(0), h.size(1), 1, device=h.device, dtype=h.dtype)
        if self._needs_c and not self._initialised:
            raise RuntimeError("CentralityGate.set_graph_diag(...) must be called before use.")
        B, N, _ = h.shape
        gate_logits = self.bias.expand(B, N)
        if self._needs_c:
            c = alpha @ self.diag_powers  # [B, N]
            if self.gate_mode == "shuffle_c":
                if self.c_perm is None:
                    raise RuntimeError("shuffle_c requires c_perm from set_c_perm/bind_graph")
                c = torch.gather(c, 1, self.c_perm)
            gate_logits = gate_logits + self.a * c
        if self._needs_h:
            h_norm = torch.linalg.vector_norm(h, dim=-1)
            gate_logits = gate_logits + self.b * h_norm
        return torch.sigmoid(gate_logits).unsqueeze(-1)


@torch.no_grad()
def sym_normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Return sparse Ã = D^{-1/2}(A+I)D^{-1/2} (documented PIANO graph)."""
    if adj.is_sparse:
        a = adj.to_dense().float()
    else:
        a = adj.float()
    if a.dim() != 2 or a.size(0) != a.size(1):
        raise ValueError(f"Expected square adjacency, got {tuple(a.shape)}")
    n = a.size(0)
    eye = torch.eye(n, device=a.device, dtype=a.dtype)
    a = a + eye
    deg = a.sum(dim=-1).clamp(min=1e-8)
    dinv = deg.pow(-0.5)
    a_norm = dinv.unsqueeze(-1) * a * dinv.unsqueeze(0)
    return a_norm.to_sparse_coo().coalesce()


@torch.no_grad()
def precompute_diag_powers(
    a_sparse: torch.Tensor,
    max_order: int,
    eye_chunk: int = 256,
    node_start: int = 0,
    node_end: Optional[int] = None,
    log_every: int = 0,
) -> torch.Tensor:
    """Return ``[L+1, node_end-node_start]`` containing ``diag(Atilde^k)`` for k=0..L.

    Default ``node_start=0, node_end=None`` is the full ``[L+1, N]`` tensor.
    """
    import time as _time

    N = a_sparse.size(0)
    if node_end is None:
        node_end = N
    if not (0 <= node_start < node_end <= N):
        raise ValueError(f"bad node slice [{node_start}, {node_end}) for N={N}")
    width = node_end - node_start
    diag = torch.zeros(max_order + 1, width, device=a_sparse.device, dtype=a_sparse.dtype)
    diag[0] = 1.0
    if max_order == 0:
        return diag
    n_chunks = (width + eye_chunk - 1) // eye_chunk
    t0 = _time.time()
    for ci, start in enumerate(range(node_start, node_end, eye_chunk)):
        end = min(start + eye_chunk, node_end)
        w = end - start
        cols = torch.zeros(N, w, device=a_sparse.device, dtype=a_sparse.dtype)
        idx = torch.arange(start, end, device=a_sparse.device)
        loc = torch.arange(w, device=a_sparse.device)
        cols[idx, loc] = 1.0
        p_k = cols
        sl = slice(start - node_start, end - node_start)
        for k in range(1, max_order + 1):
            p_k = torch.sparse.mm(a_sparse, p_k)
            diag[k, sl] = p_k[idx, loc]
        if log_every and (ci + 1) % log_every == 0:
            print(
                f"  [sig] chunk {ci + 1}/{n_chunks} nodes [{start},{end}) "
                f"{_time.time() - t0:.0f}s",
                flush=True,
            )
    return diag


__all__ = [
    "PathIntegralOperator",
    "StateAdaptiveAttention",
    "CentralityGate",
    "sym_normalize_adjacency",
    "precompute_diag_powers",
]
