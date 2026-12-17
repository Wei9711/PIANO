"""PIANO: Path-Integral Adaptive Neural ODE.

End-to-end model for grid-structured and irregular-graph spatio-temporal
forecasting. The continuous-time vector field is

    dH/dt = gamma(H, alpha) * sigma( M_theta(H, t) H W ) - delta * H,

where

    M_theta(H, t) = sum_{k=0}^L  alpha_k(H, t) * Atilde^k,
    alpha(H, t)   = softmax(MLP(...)) or a static mixture,
    gamma_i       = sigmoid(a * c_i + b * ||h_i||).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "AdaPI-GODE / PIANO requires torchdiffeq. Install with `pip install torchdiffeq`."
    ) from e

from .encoders import CNNDecoder, CNNEncoder, MLPDecoder, MLPEncoder
from .graph_builder import build_grid_adjacency
from .initial_alpha import INITIAL_ALPHA_MODES, initial_alpha, initial_alpha_scope
from .operators import (
    CentralityGate,
    PathIntegralOperator,
    StateAdaptiveAttention,
    precompute_diag_powers,
)


class PIANOVectorField(nn.Module):
    """The PIANO vector field ``f_theta(t, H)`` used by torchdiffeq.odeint."""

    def __init__(
        self,
        latent_dim: int,
        max_order: int,
        attention_hidden: int = 64,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        decay: float = 0.0,
        alpha_mode: str = "ht",
        gate_mode: str = "full",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_order = max_order
        self.learn_alpha = learn_alpha
        self.decay = float(decay)
        # ht | h | t | h0 | h0t | uniform | fixed (learned global) | boltzmann
        self.alpha_mode = alpha_mode
        self._initial_state = None
        self._initial_alpha = None
        if alpha_mode in INITIAL_ALPHA_MODES and not learn_alpha:
            raise ValueError("h0/h0t controls require learn_alpha=True")

        gm = str(gate_mode).lower()
        if not use_centrality_gate:
            gm = "off"
        self.gate_mode = gm
        self.use_centrality_gate = gm != "off"

        self.path_integral = PathIntegralOperator(max_order=max_order)

        if alpha_mode == "uniform":
            self.attention = None
            self.register_parameter("fixed_log_alpha", None)
            self.learn_alpha = False
        elif alpha_mode == "fixed":
            # Learned global mixture (one α vector, independent of H and t).
            # Zeros init → uniform softmax at start.
            self.attention = None
            self.register_parameter(
                "fixed_log_alpha",
                nn.Parameter(torch.zeros(max_order + 1, dtype=torch.float32)),
            )
            self.learn_alpha = True
        elif learn_alpha and alpha_mode in {"ht", "h", "t", "h0", "h0t"}:
            self.attention = StateAdaptiveAttention(
                latent_dim=latent_dim,
                max_order=max_order,
                hidden_dim=attention_hidden,
                alpha_mode="ht" if alpha_mode in INITIAL_ALPHA_MODES else alpha_mode,
            )
            self.register_parameter("fixed_log_alpha", None)
        else:
            # Non-learnable PAN-Boltzmann fallback alpha_k ~ exp(-k).
            self.attention = None
            self.register_parameter(
                "fixed_log_alpha",
                nn.Parameter(
                    -torch.arange(max_order + 1, dtype=torch.float32),
                    requires_grad=False,
                ),
            )
            self.learn_alpha = False

        if self.use_centrality_gate:
            self.gate = CentralityGate(
                latent_dim=latent_dim, max_order=max_order, gate_mode=gm
            )
        else:
            self.gate = None

        self.W = nn.Linear(latent_dim, latent_dim, bias=True)
        self.activation = nn.GELU()
        self.a_sparse: Optional[torch.Tensor] = None
        self.pool_mask: Optional[torch.Tensor] = None
        self._nfe = 0
        self._log_alpha = False
        self._alpha_trace: list = []
        self._forced_alpha_grid: Optional[torch.Tensor] = None
        self._forced_u: Optional[torch.Tensor] = None
        self._forced_T: float = 1.0

    def set_forced_alpha_grid(
        self,
        alpha_u: Optional[torch.Tensor],
        u: Optional[torch.Tensor] = None,
        T: float = 1.0,
    ) -> None:
        """Force α(u) on the normalized ODE grid. ``alpha_u`` is [J, L+1] or [B, J, L+1]."""
        self._forced_alpha_grid = alpha_u
        self._forced_u = u
        self._forced_T = float(T)

    def clear_forced_alpha(self) -> None:
        self._forced_alpha_grid = None
        self._forced_u = None

    def bind_graph(
        self,
        a_sparse: torch.Tensor,
        diag_powers: Optional[torch.Tensor] = None,
        c_perm: Optional[torch.Tensor] = None,
    ) -> None:
        self.a_sparse = a_sparse
        if self.gate is not None:
            if self.gate._needs_c:
                if diag_powers is None:
                    diag_powers = precompute_diag_powers(a_sparse, self.max_order)
                self.gate.set_graph_diag(diag_powers)
            self.gate.set_c_perm(c_perm)

    def reset_nfe(self) -> None:
        self._nfe = 0

    def set_pool_mask(self, pool_mask: Optional[torch.Tensor]) -> None:
        self.pool_mask = pool_mask

    def reset_alpha_trace(self) -> None:
        self._alpha_trace = []

    def alpha_trace(self) -> list:
        return list(self._alpha_trace)

    @property
    def nfe(self) -> int:
        return self._nfe

    def _alpha(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self._forced_alpha_grid is not None:
            alpha = self._interpolate_forced_alpha(h, t)
        elif self.alpha_mode in INITIAL_ALPHA_MODES:
            alpha = initial_alpha(self, h, t)
        elif self.alpha_mode == "uniform":
            B = h.size(0)
            L1 = self.max_order + 1
            alpha = torch.full((B, L1), 1.0 / L1, device=h.device, dtype=h.dtype)
        elif self.attention is not None:
            alpha = self.attention(h, t, pool_mask=self.pool_mask)
        else:
            logits = self.fixed_log_alpha.unsqueeze(0).expand(h.size(0), -1)
            alpha = torch.softmax(logits, dim=-1)
        if self._log_alpha:
            t_val = float(t.detach().reshape(-1)[0].item()) if t.numel() else float("nan")
            self._alpha_trace.append({"t": t_val, "alpha": alpha.detach()[0].cpu().tolist()})
        return alpha

    def _interpolate_forced_alpha(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        grid = self._forced_alpha_grid
        assert grid is not None
        T = self._forced_T if self._forced_T > 0 else 1.0
        t_scalar = t.reshape(-1)[0].to(dtype=grid.dtype)
        u = (t_scalar / T).clamp(0.0, 1.0)
        if self._forced_u is None:
            ju = torch.linspace(0.0, 1.0, grid.shape[-2], device=grid.device, dtype=grid.dtype)
        else:
            ju = self._forced_u.to(device=grid.device, dtype=grid.dtype)
        # linear interpolation along u
        idx = torch.searchsorted(ju, u.unsqueeze(0)).clamp(1, ju.numel() - 1)
        i1 = int(idx.item())
        i0 = i1 - 1
        denom = (ju[i1] - ju[i0]).clamp(min=1e-8)
        w = (u - ju[i0]) / denom
        if grid.dim() == 2:
            alpha = (1.0 - w) * grid[i0] + w * grid[i1]
            return alpha.unsqueeze(0).expand(h.size(0), -1)
        alpha = (1.0 - w) * grid[:, i0] + w * grid[:, i1]
        if alpha.size(0) == 1 and h.size(0) > 1:
            alpha = alpha.expand(h.size(0), -1)
        return alpha

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.a_sparse is None:
            raise RuntimeError("AdaPIODEFunc.bind_graph(...) must be called before integration.")
        self._nfe += 1
        alpha = self._alpha(h, t)
        mh = self.path_integral(h, self.a_sparse, alpha)
        mh = self.W(mh)
        mh = self.activation(mh)
        if self.gate is not None:
            gamma = self.gate(h, alpha)
            mh = gamma * mh
        if self.decay > 0.0:
            mh = mh - self.decay * h
        return mh


class PIANO(nn.Module):
    """End-to-end PIANO for grid forecasting (CNN encoder/decoder)."""

    def __init__(
        self,
        input_frames: int,
        output_frames: int,
        latent_dim: int = 64,
        max_order: int = 3,
        knn_k: int = 8,
        ode_method: str = "rk4",
        integration_time: float = 1.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        attention_hidden: int = 64,
        decay: float = 0.0,
        alpha_mode: str = "ht",
        gate_mode: str = "full",
    ):
        super().__init__()
        self.input_frames = input_frames
        self.output_frames = output_frames
        self.latent_dim = latent_dim
        self.max_order = max_order
        self.knn_k = knn_k
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.encoder = CNNEncoder(input_frames, latent_dim)
        self.decoder = CNNDecoder(latent_dim, output_frames)
        self.ode_func = PIANOVectorField(
            latent_dim=latent_dim,
            max_order=max_order,
            attention_hidden=attention_hidden,
            use_centrality_gate=use_centrality_gate,
            learn_alpha=learn_alpha,
            decay=decay,
            alpha_mode=alpha_mode,
            gate_mode=gate_mode,
        )
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )
        self._graph_cache: Dict[Any, Any] = {}

    def _ensure_graph(self, H: int, W: int, device: torch.device):
        key = (H, W, self.knn_k, str(device))
        if key not in self._graph_cache:
            _, a_sparse = build_grid_adjacency(H, W, self.knn_k, device)
            needs_diag = (
                self.ode_func.gate is not None and getattr(self.ode_func.gate, "_needs_c", True)
            )
            diag = precompute_diag_powers(a_sparse, self.max_order) if needs_diag else None
            self._graph_cache[key] = (a_sparse, diag)
        return self._graph_cache[key]

    @staticmethod
    def _coerce_input(x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.dim() == 5:
            B, T, C, H, W = x_seq.shape
            if C != 1:
                raise ValueError(f"Expected single-channel input, got C={C}")
            return x_seq.squeeze(2)
        if x_seq.dim() == 4:
            return x_seq
        raise ValueError(f"Unsupported input shape: {tuple(x_seq.shape)}")

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_seq = self._coerce_input(x_seq)
        B, T, H, W = x_seq.shape
        if T != self.input_frames:
            raise ValueError(f"Expected T={self.input_frames}, got T={T}")
        z0 = self.encoder(x_seq)
        _, D, h_lat, w_lat = z0.shape
        N = h_lat * w_lat
        h0 = z0.view(B, D, N).permute(0, 2, 1).contiguous()
        a_sparse, diag = self._ensure_graph(h_lat, w_lat, x_seq.device)
        c_perm = None
        if self.ode_func.gate_mode == "shuffle_c":
            c_perm = torch.stack(
                [torch.randperm(N, device=x_seq.device) for _ in range(B)], dim=0
            )
        self.ode_func.bind_graph(a_sparse, diag_powers=diag, c_perm=c_perm)
        self.ode_func.reset_nfe()
        t_eval = self.integration_time.to(x_seq.device)
        solver_kwargs = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        with initial_alpha_scope(self.ode_func, h0, t_eval[0], adjoint=self.adjoint):
            if self.adjoint:
                h_traj = odeint_adjoint(self.ode_func, h0, t_eval, **solver_kwargs)
            else:
                h_traj = odeint(self.ode_func, h0, t_eval, **solver_kwargs)
        h_T = h_traj[-1]
        z_T = h_T.permute(0, 2, 1).contiguous().view(B, D, h_lat, w_lat)
        y_pred = self.decoder(z_T)
        return y_pred.unsqueeze(2) if y_pred.dim() == 4 else y_pred


class PIANOGraph(nn.Module):
    """PIANO for irregular sensor graphs (traffic, ocean SSH, etc)."""

    def __init__(
        self,
        num_nodes: int,
        input_frames: int,
        output_frames: int,
        in_features: int,
        out_features: int,
        latent_dim: int,
        max_order: int,
        ode_method: str = "rk4",
        integration_time: float = 1.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        attention_hidden: int = 64,
        decay: float = 0.0,
        encoder_hidden: int = 0,
        decoder_hidden: int = 0,
        node_emb_dim: int = 0,
        temporal_emb_dim: int = 0,
        num_tod: int = 288,
        num_dow: int = 7,
        alpha_mode: str = "ht",
        gate_mode: str = "full",
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.input_frames = int(input_frames)
        self.output_frames = int(output_frames)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.node_emb_dim = int(node_emb_dim)
        self.temporal_emb_dim = int(temporal_emb_dim)
        self.encoder = MLPEncoder(
            in_features=self.input_frames * self.in_features,
            latent_dim=latent_dim,
            hidden_dim=encoder_hidden,
        )
        if self.node_emb_dim > 0:
            self.node_emb = nn.Parameter(torch.randn(self.num_nodes, self.node_emb_dim) * 0.05)
            self.node_proj = nn.Linear(self.node_emb_dim, latent_dim)
        else:
            self.register_parameter("node_emb", None)
            self.node_proj = None
        if self.temporal_emb_dim > 0:
            self.tod_emb = nn.Embedding(int(num_tod), self.temporal_emb_dim)
            self.dow_emb = nn.Embedding(int(num_dow), self.temporal_emb_dim)
            self.time_proj = nn.Linear(2 * self.temporal_emb_dim, latent_dim)
        else:
            self.tod_emb = None
            self.dow_emb = None
            self.time_proj = None
        self.decoder = MLPDecoder(
            latent_dim=latent_dim,
            out_frames=self.output_frames,
            out_per_frame=self.out_features,
            hidden_dim=decoder_hidden,
        )
        self.ode_func = PIANOVectorField(
            latent_dim=latent_dim,
            max_order=max_order,
            attention_hidden=attention_hidden,
            use_centrality_gate=use_centrality_gate,
            learn_alpha=learn_alpha,
            decay=decay,
            alpha_mode=alpha_mode,
            gate_mode=gate_mode,
        )
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )
        self._graph_bound = False

    def bind_graph(
        self,
        a_sparse: torch.Tensor,
        diag_powers: Optional[torch.Tensor] = None,
        c_perm: Optional[torch.Tensor] = None,
    ) -> None:
        self.ode_func.bind_graph(a_sparse, diag_powers=diag_powers, c_perm=c_perm)
        self._graph_bound = True

    def forward(
        self,
        x_seq: torch.Tensor,
        tod_idx: Optional[torch.Tensor] = None,
        dow_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._graph_bound:
            raise RuntimeError(
                "AdaPIGODEGraph.bind_graph(a_sparse, diag_powers=...) must be called before forward."
            )
        h0 = self.encoder(x_seq)
        if self.node_emb is not None:
            h0 = h0 + self.node_proj(self.node_emb).unsqueeze(0)
        if self.time_proj is not None and tod_idx is not None and dow_idx is not None:
            te = torch.cat([self.tod_emb(tod_idx), self.dow_emb(dow_idx)], dim=-1)
            h0 = h0 + self.time_proj(te).unsqueeze(1)
        if self.ode_func.gate_mode == "shuffle_c":
            B, N, _ = h0.shape
            c_perm = torch.stack(
                [torch.randperm(N, device=h0.device) for _ in range(B)], dim=0
            )
            # Re-bind only the permutation; adjacency already set via bind_graph.
            if self.ode_func.gate is not None:
                self.ode_func.gate.set_c_perm(c_perm)
        self.ode_func.reset_nfe()
        t_eval = self.integration_time.to(h0.device)
        solver_kwargs = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        with initial_alpha_scope(self.ode_func, h0, t_eval[0], adjoint=self.adjoint):
            if self.adjoint:
                h_traj = odeint_adjoint(self.ode_func, h0, t_eval, **solver_kwargs)
            else:
                h_traj = odeint(self.ode_func, h0, t_eval, **solver_kwargs)
        h_T = h_traj[-1]
        return self.decoder(h_T)


def create_piano_model(config: dict) -> PIANO:
    return PIANO(
        input_frames=config.get("input_frames", 5),
        output_frames=config.get("output_frames", 2),
        latent_dim=config.get("latent_dim", 64),
        max_order=config.get("max_order", 3),
        knn_k=config.get("knn_k", 8),
        ode_method=config.get("ode_method", "rk4"),
        integration_time=config.get("integration_time", 1.0),
        rtol=config.get("rtol", 1e-3),
        atol=config.get("atol", 1e-4),
        adjoint=config.get("adjoint", False),
        use_centrality_gate=config.get("use_centrality_gate", True),
        learn_alpha=config.get("learn_alpha", True),
        attention_hidden=config.get("attention_hidden", 64),
        decay=config.get("decay", 0.0),
        alpha_mode=config.get("alpha_mode", "ht"),
        gate_mode=config.get("gate_mode", "full"),
    )


def create_piano_graph_model(config: dict, num_nodes: int) -> PIANOGraph:
    return PIANOGraph(
        num_nodes=num_nodes,
        input_frames=config.get("input_frames", 12),
        output_frames=config.get("output_frames", 12),
        in_features=config.get("in_features", 1),
        out_features=config.get("out_features", 1),
        latent_dim=config.get("latent_dim", 64),
        max_order=config.get("max_order", 3),
        ode_method=config.get("ode_method", "rk4"),
        integration_time=config.get("integration_time", 1.0),
        rtol=config.get("rtol", 1e-3),
        atol=config.get("atol", 1e-4),
        adjoint=config.get("adjoint", False),
        use_centrality_gate=config.get("use_centrality_gate", True),
        learn_alpha=config.get("learn_alpha", True),
        attention_hidden=config.get("attention_hidden", 64),
        decay=config.get("decay", 0.0),
        encoder_hidden=config.get("encoder_hidden", 0),
        decoder_hidden=config.get("decoder_hidden", 0),
        node_emb_dim=config.get("node_emb_dim", 0),
        temporal_emb_dim=config.get("temporal_emb_dim", 0),
        num_tod=config.get("points_per_day", 288),
        num_dow=config.get("num_dow", 7),
        alpha_mode=config.get("alpha_mode", "ht"),
        gate_mode=config.get("gate_mode", "full"),
    )


# Backward-compatible aliases
AdaPIGODE = PIANO
AdaPIGODEGraph = PIANOGraph
AdaPIODEFunc = PIANOVectorField
create_adapigode_model = create_piano_model
create_adapigode_graph_model = create_piano_graph_model

__all__ = [
    "PIANO",
    "PIANOGraph",
    "PIANOVectorField",
    "create_piano_model",
    "create_piano_graph_model",
    "AdaPIGODE",
    "AdaPIGODEGraph",
    "AdaPIODEFunc",
    "create_adapigode_model",
    "create_adapigode_graph_model",
]
