"""PIANO for static graph property prediction (ZINC / Peptides-func).

Treats ODE integration horizon T as continuous depth on batched molecular graphs.
Uses a block-diagonal normalised adjacency over a PyG minibatch and per-graph
path-attention pooling (Protocol §4.1).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError as e:
    raise ImportError("PIANO static graphs require torchdiffeq.") from e

from .graph_builder import build_adjacency_from_edges
from .operators import PathIntegralOperator, _spmm_batched, precompute_diag_powers


def _scatter_mean(x: torch.Tensor, batch: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Mean pool node features per graph without torch_scatter."""
    out = torch.zeros(dim_size, x.size(-1), device=x.device, dtype=x.dtype)
    count = torch.zeros(dim_size, device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, x)
    count.index_add_(0, batch, torch.ones(x.size(0), device=x.device, dtype=x.dtype))
    return out / count.clamp(min=1.0).unsqueeze(-1)


class StaticStateAdaptiveAttention(nn.Module):
    """Per-graph alpha(t) via scatter-mean readout over batched nodes."""

    def __init__(self, latent_dim: int, max_order: int, hidden_dim: int = 64):
        super().__init__()
        self.max_order = max_order
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_order + 1),
        )

    def forward(self, h: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Return per-node alpha weights [N, L+1] (constant within each graph)."""
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        pooled = _scatter_mean(h, batch, num_graphs)
        t_emb = t.detach().to(h).expand(num_graphs, 1)
        logits = self.mlp(torch.cat([pooled, t_emb], dim=-1))
        alpha_g = torch.softmax(logits, dim=-1)  # [G, L+1]
        return alpha_g[batch]  # [N, L+1]


class StaticPathIntegralOperator(PathIntegralOperator):
    """Path integral with per-node alpha rows [N, L+1]."""

    def forward(self, h: torch.Tensor, a_sparse: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        if h.dim() == 2:
            h = h.unsqueeze(0)
        if alpha.dim() != 2 or alpha.size(0) != h.size(1):
            raise ValueError(f"Expected alpha [N, L+1], h [1,N,D]; got {alpha.shape}, {h.shape}")
        L = self.max_order
        alpha_n = alpha.unsqueeze(0)  # [1, N, L+1]
        p = alpha_n[:, :, L : L + 1] * h
        for k in range(L - 1, -1, -1):
            p = alpha_n[:, :, k : k + 1] * h + _spmm_batched(a_sparse, p)
        return p


class StaticCentralityGate(nn.Module):
    """Graph-shared alpha with per-node centrality from block-diag diag(Â^k)."""

    def __init__(self, latent_dim: int, max_order: int):
        super().__init__()
        self.max_order = max_order
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("diag_powers", torch.zeros(max_order + 1, 1), persistent=False)

    def set_graph_diag(self, diag_powers: torch.Tensor) -> None:
        self.diag_powers = diag_powers

    def forward(self, h: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        # alpha: [N, L+1], diag_powers: [L+1, N]
        c = (alpha * self.diag_powers.T).sum(dim=-1)
        h_norm = torch.linalg.vector_norm(h, dim=-1)
        gate_logits = self.a * c + self.b * h_norm + self.bias
        return torch.sigmoid(gate_logits).unsqueeze(-1)


class StaticCentralityFiLM(nn.Module):
    """FiLM modulation from the full closed-walk signature s_i=[(Ahat^k)_ii]_k.

    Unlike the scalar gate (which only rescales the message magnitude by a
    sigmoid of a collapsed centrality scalar), this injects the per-order
    closed-walk vector as a learned PER-CHANNEL scale+shift, so topology enters
    the update as a feature direction rather than a uniform multiplier:
        mh <- (1 + scale_i) * mh + shift_i,   (scale_i, shift_i) = MLP(s_i).
    Last layer is zero-initialised so the model starts at identity modulation.
    """

    def __init__(self, latent_dim: int, max_order: int, hidden: int = 64):
        super().__init__()
        self.max_order = max_order
        self.in_norm = nn.LayerNorm(max_order + 1)
        self.net = nn.Sequential(
            nn.Linear(max_order + 1, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * latent_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("diag_powers", torch.zeros(max_order + 1, 1), persistent=False)

    def set_graph_diag(self, diag_powers: torch.Tensor) -> None:
        self.diag_powers = diag_powers

    def forward(self, h: torch.Tensor, alpha: torch.Tensor):
        s = self.in_norm(self.diag_powers.T)  # [N, L+1] closed-walk signature
        scale, shift = self.net(s).chunk(2, dim=-1)
        return scale, shift


class PIANOStaticODEFunc(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        max_order: int,
        attention_hidden: int = 64,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        decay: float = 0.0,
        gate_mode: str = "scalar",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_order = max_order
        self.use_centrality_gate = use_centrality_gate
        self.gate_mode = gate_mode
        self.learn_alpha = learn_alpha
        self.decay = float(decay)
        self.path_integral = StaticPathIntegralOperator(max_order=max_order)
        if learn_alpha:
            self.attention = StaticStateAdaptiveAttention(latent_dim, max_order, attention_hidden)
            self.register_parameter("fixed_log_alpha", None)
        else:
            self.attention = None
            self.register_parameter(
                "fixed_log_alpha",
                nn.Parameter(-torch.arange(max_order + 1, dtype=torch.float32), requires_grad=False),
            )
        if not use_centrality_gate:
            self.gate = None
        elif gate_mode == "film":
            self.gate = StaticCentralityFiLM(latent_dim, max_order)
        else:
            self.gate = StaticCentralityGate(latent_dim, max_order)
        self.W = nn.Linear(latent_dim, latent_dim)
        self.activation = nn.GELU()
        self.a_sparse: Optional[torch.Tensor] = None
        self.batch: Optional[torch.Tensor] = None
        self._nfe = 0

    def bind_graph(self, a_sparse: torch.Tensor, diag_powers: torch.Tensor, batch: torch.Tensor) -> None:
        self.a_sparse = a_sparse
        self.batch = batch
        if self.gate is not None:
            self.gate.set_graph_diag(diag_powers)

    def reset_nfe(self) -> None:
        self._nfe = 0

    @property
    def nfe(self) -> int:
        return self._nfe

    def _alpha(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.attention is not None:
            return self.attention(h, t, self.batch)
        logits = self.fixed_log_alpha.unsqueeze(0).expand(h.size(0), -1)
        return torch.softmax(logits, dim=-1)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.a_sparse is None or self.batch is None:
            raise RuntimeError("bind_graph(...) required before ODE integration.")
        self._nfe += 1
        alpha = self._alpha(h, t)
        mh = self.path_integral(h.unsqueeze(0), self.a_sparse, alpha).squeeze(0)
        mh = self.activation(self.W(mh))
        if self.gate is not None:
            if self.gate_mode == "film":
                scale, shift = self.gate(h, alpha)
                mh = (1.0 + scale) * mh + shift
            else:
                mh = self.gate(h, alpha) * mh
        if self.decay > 0:
            mh = mh - self.decay * h
        return mh


class AtomEncoder(nn.Module):
    def __init__(self, num_atom_types: int = 28, latent_dim: int = 64):
        super().__init__()
        self.emb = nn.Embedding(num_atom_types + 1, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.squeeze(-1)
        return self.emb(x.long().clamp(min=0))


class GraphPropertyHead(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int = 128, out_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        num_graphs = int(batch.max().item()) + 1
        pooled = _scatter_mean(h, batch, num_graphs)
        return self.net(pooled)


class PIANOStaticGraph(nn.Module):
    """PIANO static-graph encoder: AtomEncoder -> ODE -> global pool -> head."""

    def __init__(
        self,
        num_atom_types: int = 28,
        latent_dim: int = 64,
        max_order: int = 5,
        integration_time: float = 1.0,
        ode_method: str = "rk4",
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        attention_hidden: int = 64,
        decay: float = 0.0,
        gate_mode: str = "scalar",
        task: str = "regression",
        num_classes: int = 1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_order = max_order
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.task = task
        out_dim = num_classes if task == "classification" else 1
        self.encoder = AtomEncoder(num_atom_types, latent_dim)
        self.ode_func = PIANOStaticODEFunc(
            latent_dim=latent_dim,
            max_order=max_order,
            attention_hidden=attention_hidden,
            use_centrality_gate=use_centrality_gate,
            learn_alpha=learn_alpha,
            decay=decay,
            gate_mode=gate_mode,
        )
        self.head = GraphPropertyHead(latent_dim, hidden_dim=max(128, latent_dim * 2), out_dim=out_dim)
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )

    def _bind_batch(self, edge_index: torch.Tensor, num_nodes: int, batch: torch.Tensor, device: torch.device):
        a_sparse = build_adjacency_from_edges(edge_index, num_nodes).to(device)
        diag = precompute_diag_powers(a_sparse, self.max_order)
        self.ode_func.bind_graph(a_sparse, diag, batch.to(device))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = x.device
        num_nodes = x.size(0)
        h0 = self.encoder(x)
        self._bind_batch(edge_index, num_nodes, batch, device)
        self.ode_func.reset_nfe()
        t_eval = self.integration_time.to(device)
        solver_kwargs = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        if self.adjoint:
            h_traj = odeint_adjoint(self.ode_func, h0, t_eval, **solver_kwargs)
        else:
            h_traj = odeint(self.ode_func, h0, t_eval, **solver_kwargs)
        h_T = h_traj[-1]
        return self.head(h_T, batch)


def create_piano_static_model(cfg: dict) -> PIANOStaticGraph:
    return PIANOStaticGraph(
        num_atom_types=cfg.get("num_atom_types", 28),
        latent_dim=cfg.get("latent_dim", 64),
        max_order=cfg.get("max_order", 5),
        integration_time=cfg.get("integration_time", 1.0),
        ode_method=cfg.get("ode_method", "rk4"),
        rtol=cfg.get("rtol", 1e-3),
        atol=cfg.get("atol", 1e-4),
        adjoint=cfg.get("adjoint", False),
        use_centrality_gate=cfg.get("use_centrality_gate", True),
        learn_alpha=cfg.get("learn_alpha", True),
        attention_hidden=cfg.get("attention_hidden", 64),
        decay=cfg.get("decay", 0.0),
        gate_mode=cfg.get("gate_mode", "scalar"),
        task=cfg.get("task", "regression"),
        num_classes=cfg.get("num_classes", 1),
    )


__all__ = ["PIANOStaticGraph", "create_piano_static_model"]
