"""Matched GraphODE baselines for mechanism isolation (Exp A).

Same MLP encoder/decoder / solver budget as PIANO; only the vector field changes:

* ``grand_nl`` — paper-faithful GRAND-nl: ∂x/∂t = α (A(t)x − x) with
  scaled-dot attention A(t) recomputed every NFE
* ``hope``     — second-order temporal dynamics with fixed one-hop spatial mixing
* ``one_hop``  — first-order fixed one-hop GraphODE

Used by graph-wave (static sparse adj -> dense) and Springs (batched dense adj).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError as e:  # pragma: no cover
    raise ImportError("requires torchdiffeq") from e

from .encoders import MLPDecoder, MLPEncoder


def sparse_to_dense(a_sparse: torch.Tensor, n: int) -> torch.Tensor:
    """Convert coalesced sparse COO [N,N] to dense float."""
    if a_sparse.is_sparse:
        return a_sparse.to_dense().float()
    if a_sparse.dim() == 2 and a_sparse.size(0) == n:
        return a_sparse.float()
    raise ValueError(f"Unexpected adjacency shape {tuple(a_sparse.shape)}")


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric normalise with self-loops. adj is [N,N] or [B,N,N]."""
    if adj.dim() == 2:
        n = adj.size(0)
        eye = torch.eye(n, device=adj.device, dtype=adj.dtype)
        a = adj + eye
        deg = a.sum(dim=-1).clamp(min=1e-8)
        dinv = deg.pow(-0.5)
        return dinv.unsqueeze(-1) * a * dinv.unsqueeze(0)
    B, N, _ = adj.shape
    eye = torch.eye(N, device=adj.device, dtype=adj.dtype).expand(B, N, N)
    a = adj + eye
    deg = a.sum(dim=-1).clamp(min=1e-8)
    dinv = deg.pow(-0.5)
    return dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)


class GRANDNLVectorField(nn.Module):
    """Paper-faithful GRAND-nl diffusivity:

        ∂x_i/∂t = α Σ_{j∈N(i)} a(x_i, x_j) (x_j − x_i)
                 = α (A(t) x − x)

    where A(t) is scaled-dot attention recomputed every ODE NFE
    (``function=transformer`` path), masked to graph neighbours.
    W_Q / W_K are bias-free and constant-initialised (1e-5) as in the
    official GRAND recipe; α is a learnable scalar.
    """

    def __init__(self, latent_dim: int, attention_hidden: int = 64, decay: float = 0.0):
        super().__init__()
        self.latent_dim = latent_dim
        # ``decay`` kept for API compatibility with matched factory; unused
        # in the paper form (optional source β x_0 is not enabled here).
        self.decay = float(decay)
        self.q = nn.Linear(latent_dim, attention_hidden, bias=False)
        self.k = nn.Linear(latent_dim, attention_hidden, bias=False)
        nn.init.constant_(self.q.weight, 1e-5)
        nn.init.constant_(self.k.weight, 1e-5)
        self.alpha = nn.Parameter(torch.ones(1))
        self.a_norm: Optional[torch.Tensor] = None
        self._nfe = 0
        self._scale = attention_hidden ** -0.5

    def bind_graph(self, a_norm: torch.Tensor, diag_powers=None) -> None:
        # Only the support (edges / self-loops) is used as an attention mask.
        self.a_norm = a_norm

    def reset_nfe(self) -> None:
        self._nfe = 0

    @property
    def nfe(self) -> int:
        return self._nfe

    def _attention(self, h: torch.Tensor) -> torch.Tensor:
        """Right-stochastic A(t) over graph neighbours (incl. self if present)."""
        q = self.q(h)
        k = self.k(h)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self._scale
        if self.a_norm.dim() == 2:
            mask = self.a_norm > 0
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        else:
            mask = self.a_norm > 0
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return torch.nan_to_num(attn, nan=0.0)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.a_norm is None:
            raise RuntimeError("bind_graph required")
        self._nfe += 1
        a_t = self._attention(h)
        # α (A(t) h − h)
        return self.alpha * (torch.matmul(a_t, h) - h)


class HOPEVectorField(nn.Module):
    """State is [h, v] along last dim (2D). dh/dt=v, dv/dt=sigma(W A h) - gamma v."""

    def __init__(self, latent_dim: int, damp: float = 0.1, decay: float = 0.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.damp = float(damp)
        self.decay = float(decay)
        self.W = nn.Linear(latent_dim, latent_dim)
        self.activation = nn.GELU()
        self.a_norm: Optional[torch.Tensor] = None
        self._nfe = 0

    def bind_graph(self, a_norm: torch.Tensor, diag_powers=None) -> None:
        self.a_norm = a_norm

    def reset_nfe(self) -> None:
        self._nfe = 0

    @property
    def nfe(self) -> int:
        return self._nfe

    def _one_hop(self, h: torch.Tensor) -> torch.Tensor:
        if self.a_norm.dim() == 2:
            return torch.matmul(self.a_norm.unsqueeze(0), h)
        return torch.bmm(self.a_norm, h)

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.a_norm is None:
            raise RuntimeError("bind_graph required")
        self._nfe += 1
        d = self.latent_dim
        h, v = state[..., :d], state[..., d:]
        force = self.activation(self.W(self._one_hop(h)))
        dv = force - self.damp * v
        if self.decay > 0.0:
            dv = dv - self.decay * h
        return torch.cat([v, dv], dim=-1)


class _OneHopVectorField(nn.Module):
    """dH/dt = sigma(W A H) — fixed one-hop GraphODE."""

    def __init__(self, latent_dim: int, decay: float = 0.0):
        super().__init__()
        self.W = nn.Linear(latent_dim, latent_dim)
        self.activation = nn.GELU()
        self.decay = float(decay)
        self.a_norm: Optional[torch.Tensor] = None
        self._nfe = 0

    def bind_graph(self, a_norm: torch.Tensor, diag_powers=None) -> None:
        self.a_norm = a_norm

    def reset_nfe(self) -> None:
        self._nfe = 0

    @property
    def nfe(self) -> int:
        return self._nfe

    def forward(self, t, h):
        self._nfe += 1
        if self.a_norm.dim() == 2:
            mh = torch.matmul(self.a_norm.unsqueeze(0), h)
        else:
            mh = torch.bmm(self.a_norm, h)
        mh = self.activation(self.W(mh))
        if self.decay > 0.0:
            mh = mh - self.decay * h
        return mh


class MatchedGraphODE(nn.Module):
    """PIANOGraph-compatible shell with swappable ODE (grand_nl / hope / one_hop)."""

    def __init__(
        self,
        num_nodes: int,
        ode_kind: str = "grand_nl",
        input_frames: int = 10,
        output_frames: int = 20,
        in_features: int = 4,
        out_features: int = 4,
        latent_dim: int = 64,
        ode_method: str = "rk4",
        integration_time: float = 1.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        attention_hidden: int = 64,
        decay: float = 0.0,
        encoder_hidden: int = 128,
        decoder_hidden: int = 128,
        hope_damp: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.ode_kind = ode_kind
        self.latent_dim = latent_dim
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.encoder = MLPEncoder(
            in_features=input_frames * in_features,
            latent_dim=latent_dim,
            hidden_dim=encoder_hidden,
        )
        self.decoder = MLPDecoder(
            latent_dim=latent_dim,
            out_frames=output_frames,
            out_per_frame=out_features,
            hidden_dim=decoder_hidden,
        )
        if ode_kind == "grand_nl":
            self.ode_func = GRANDNLVectorField(latent_dim, attention_hidden, decay)
        elif ode_kind == "hope":
            self.ode_func = HOPEVectorField(latent_dim, damp=hope_damp, decay=decay)
        elif ode_kind == "one_hop":
            self.ode_func = _OneHopVectorField(latent_dim, decay)
        else:
            raise ValueError(f"Unknown ode_kind={ode_kind}")
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )
        self._graph_bound = False

    def bind_graph(self, a_sparse: torch.Tensor, diag_powers=None) -> None:
        dense = sparse_to_dense(a_sparse, self.num_nodes)
        a_norm = normalize_adj(dense)
        self.ode_func.bind_graph(a_norm)
        self._graph_bound = True

    def forward(self, x_seq: torch.Tensor, tod_idx=None, dow_idx=None) -> torch.Tensor:
        if not self._graph_bound:
            raise RuntimeError("bind_graph required")
        h0 = self.encoder(x_seq)
        self.ode_func.reset_nfe()
        t_eval = self.integration_time.to(h0.device)
        kw = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        solver = odeint_adjoint if self.adjoint else odeint
        if self.ode_kind == "hope":
            state0 = torch.cat([h0, torch.zeros_like(h0)], dim=-1)
            traj = solver(self.ode_func, state0, t_eval, **kw)
            h_T = traj[-1][..., : self.latent_dim]
        else:
            traj = solver(self.ode_func, h0, t_eval, **kw)
            h_T = traj[-1]
        return self.decoder(h_T)


class MatchedParticleODE(nn.Module):
    """PIANOParticles-compatible shell with swappable ODE."""

    def __init__(
        self,
        ode_kind: str = "grand_nl",
        input_frames: int = 10,
        output_frames: int = 20,
        in_features: int = 4,
        out_features: int = 4,
        latent_dim: int = 64,
        ode_method: str = "rk4",
        integration_time: float = 1.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        attention_hidden: int = 64,
        decay: float = 0.0,
        encoder_hidden: int = 128,
        decoder_hidden: int = 128,
        hope_damp: float = 0.1,
        **_kwargs,
    ):
        super().__init__()
        self.ode_kind = ode_kind
        self.latent_dim = latent_dim
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.encoder = MLPEncoder(
            in_features=input_frames * in_features,
            latent_dim=latent_dim,
            hidden_dim=encoder_hidden,
        )
        self.decoder = MLPDecoder(
            latent_dim=latent_dim,
            out_frames=output_frames,
            out_per_frame=out_features,
            hidden_dim=decoder_hidden,
        )
        if ode_kind == "grand_nl":
            self.ode_func = GRANDNLVectorField(latent_dim, attention_hidden, decay)
        elif ode_kind == "hope":
            self.ode_func = HOPEVectorField(latent_dim, damp=hope_damp, decay=decay)
        elif ode_kind == "one_hop":
            self.ode_func = _OneHopVectorField(latent_dim, decay)
        else:
            raise ValueError(f"Unknown ode_kind={ode_kind}")
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )

    def forward(self, x_seq: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        from .adapigode_particles import normalize_adj_batched

        a_norm = normalize_adj_batched(adj)
        self.ode_func.bind_graph(a_norm)
        self.ode_func.reset_nfe()
        h0 = self.encoder(x_seq)
        t_eval = self.integration_time.to(h0.device)
        kw = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        solver = odeint_adjoint if self.adjoint else odeint
        if self.ode_kind == "hope":
            state0 = torch.cat([h0, torch.zeros_like(h0)], dim=-1)
            traj = solver(self.ode_func, state0, t_eval, **kw)
            h_T = traj[-1][..., : self.latent_dim]
        else:
            traj = solver(self.ode_func, h0, t_eval, **kw)
            h_T = traj[-1]
        return self.decoder(h_T)


def create_matched_graph_model(cfg: dict, num_nodes: int) -> MatchedGraphODE:
    return MatchedGraphODE(
        num_nodes=num_nodes,
        ode_kind=cfg.get("ode_kind", cfg.get("model", "grand_nl")),
        input_frames=cfg.get("input_frames", 10),
        output_frames=cfg.get("output_frames", 20),
        in_features=cfg.get("in_features", 4),
        out_features=cfg.get("out_features", 4),
        latent_dim=cfg.get("latent_dim", 64),
        ode_method=cfg.get("ode_method", "rk4"),
        integration_time=cfg.get("integration_time", 1.0),
        rtol=cfg.get("rtol", 1e-3),
        atol=cfg.get("atol", 1e-4),
        adjoint=cfg.get("adjoint", False),
        attention_hidden=cfg.get("attention_hidden", 64),
        decay=cfg.get("decay", 0.0),
        encoder_hidden=cfg.get("encoder_hidden", 128),
        decoder_hidden=cfg.get("decoder_hidden", 128),
        hope_damp=cfg.get("hope_damp", 0.1),
    )


def create_matched_particles_model(cfg: dict) -> MatchedParticleODE:
    return MatchedParticleODE(
        ode_kind=cfg.get("ode_kind", cfg.get("model", "grand_nl")),
        input_frames=cfg.get("input_frames", 10),
        output_frames=cfg.get("output_frames", 20),
        in_features=cfg.get("in_features", 4),
        out_features=cfg.get("out_features", 4),
        latent_dim=cfg.get("latent_dim", 64),
        ode_method=cfg.get("ode_method", "rk4"),
        integration_time=cfg.get("integration_time", 1.0),
        rtol=cfg.get("rtol", 1e-3),
        atol=cfg.get("atol", 1e-4),
        adjoint=cfg.get("adjoint", False),
        attention_hidden=cfg.get("attention_hidden", 64),
        decay=cfg.get("decay", 0.0),
        encoder_hidden=cfg.get("encoder_hidden", 128),
        decoder_hidden=cfg.get("decoder_hidden", 128),
        hope_damp=cfg.get("hope_damp", 0.1),
    )


__all__ = [
    "GRANDNLVectorField",
    "HOPEVectorField",
    "MatchedGraphODE",
    "MatchedParticleODE",
    "create_matched_graph_model",
    "create_matched_particles_model",
]
