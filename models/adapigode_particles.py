"""PIANO for interacting particles with PER-SAMPLE interaction graphs.

NRI-style benchmarks (Springs, Charged) give every trajectory its own
random interaction graph, so the operator must accept a *batched* dense
adjacency ``[B, N, N]`` rather than a single shared sparse one.  Since N
is small (5-20 particles), a dense ``bmm`` formulation is both simplest
and fastest, and it expresses exactly the same path-integral math as the
sparse operator used elsewhere.

The encoder/decoder are per-node MLPs (no spatial mixing), so the graph
operator is the ONLY channel for spatial information.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from .initial_alpha import INITIAL_ALPHA_MODES, initial_alpha, initial_alpha_scope

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError as e:  # pragma: no cover
    raise ImportError("requires torchdiffeq") from e

from .encoders import MLPDecoder, MLPEncoder
from .operators import StateAdaptiveAttention


def normalize_adj_batched(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric-normalised adjacency with self-loops, batched."""
    B, N, _ = adj.shape
    eye = torch.eye(N, device=adj.device, dtype=adj.dtype).expand(B, N, N)
    a = adj + eye
    deg = a.sum(dim=-1)
    dinv = deg.clamp(min=1e-8).pow(-0.5)
    return dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)


def diag_powers_batched(a_norm: torch.Tensor, max_order: int) -> torch.Tensor:
    """Return ``[B, L+1, N]`` diagonals of A~^k (k=0..L), batched."""
    B, N, _ = a_norm.shape
    diag = torch.zeros(B, max_order + 1, N, device=a_norm.device, dtype=a_norm.dtype)
    diag[:, 0] = 1.0
    ak = torch.eye(N, device=a_norm.device, dtype=a_norm.dtype).expand(B, N, N).clone()
    for k in range(1, max_order + 1):
        ak = torch.bmm(ak, a_norm)
        diag[:, k] = torch.diagonal(ak, dim1=-2, dim2=-1)
    return diag

_GATE_MODES = {"full", "feature_only", "structure_only", "off", "shuffle_c"}


class PIANOParticleVectorField(nn.Module):
    """Dense, batched-graph version of the PIANO vector field."""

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
        self.decay = float(decay)
        self.alpha_mode = alpha_mode
        self._initial_state = None
        self._initial_alpha = None
        if alpha_mode in INITIAL_ALPHA_MODES and not learn_alpha:
            raise ValueError("h0/h0t controls require learn_alpha=True")

        gm = str(gate_mode).lower()
        if gm not in _GATE_MODES:
            raise ValueError(f"gate_mode must be one of {sorted(_GATE_MODES)}, got {gate_mode!r}")
        # --no_gate / use_centrality_gate=False forces off
        if not use_centrality_gate:
            gm = "off"
        self.gate_mode = gm
        self.use_centrality_gate = gm != "off"
        self._needs_c = gm in {"full", "structure_only", "shuffle_c"}
        self._needs_h = gm in {"full", "feature_only", "shuffle_c"}

        if alpha_mode == "uniform":
            self.attention = None
            self.register_parameter("fixed_log_alpha", None)
            self.learn_alpha = False
        elif alpha_mode == "fixed" and learn_alpha:
            # Learned global mixture (Scale semantics): α=softmax(z), z∈R^{L+1}
            # independent of H and t; zeros init → uniform mixture at start.
            self.attention = None
            self.register_parameter(
                "fixed_log_alpha",
                nn.Parameter(torch.zeros(max_order + 1, dtype=torch.float32)),
            )
            self.learn_alpha = True
        elif alpha_mode in {"boltzmann", "fixed"} and not learn_alpha:
            # Analytical Boltzmann baseline α_k ∝ exp(-k); not trainable.
            # Historical Springs configs used alpha_mode="fixed" + learn_alpha=False.
            self.attention = None
            self.register_parameter(
                "fixed_log_alpha",
                nn.Parameter(
                    -torch.arange(max_order + 1, dtype=torch.float32),
                    requires_grad=False,
                ),
            )
            self.learn_alpha = False
        elif learn_alpha and alpha_mode in {"ht", "h", "t", "h0", "h0t"}:
            self.attention = StateAdaptiveAttention(
                latent_dim, max_order, attention_hidden,
                alpha_mode="ht" if alpha_mode in INITIAL_ALPHA_MODES else alpha_mode
            )
            self.register_parameter("fixed_log_alpha", None)
            self.learn_alpha = True
        else:
            # Fallback: non-learnable Boltzmann (legacy learn_alpha=False paths).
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
            # Always register a,b,bias so checkpoints stay compatible; unused
            # terms are zeroed / unused in forward depending on gate_mode.
            self.gate_a = nn.Parameter(torch.tensor(1.0))
            self.gate_b = nn.Parameter(torch.tensor(1.0))
            self.gate_bias = nn.Parameter(torch.tensor(0.0))
            if gm == "feature_only":
                self.gate_a.requires_grad_(False)
                self.gate_a.data.zero_()
            elif gm == "structure_only":
                self.gate_b.requires_grad_(False)
                self.gate_b.data.zero_()

        self.W = nn.Linear(latent_dim, latent_dim, bias=True)
        self.activation = nn.GELU()

        self.a_norm: Optional[torch.Tensor] = None      # [B, N, N]
        self.diag_powers: Optional[torch.Tensor] = None  # [B, L+1, N]
        self.c_perm: Optional[torch.Tensor] = None       # [B, N] for shuffle_c
        self._nfe = 0

    def bind_graph(
        self,
        a_norm: torch.Tensor,
        diag_powers: Optional[torch.Tensor] = None,
        c_perm: Optional[torch.Tensor] = None,
    ):
        self.a_norm = a_norm
        if self._needs_c:
            if diag_powers is None:
                diag_powers = diag_powers_batched(a_norm, self.max_order)
            self.diag_powers = diag_powers
        else:
            self.diag_powers = None
        self.c_perm = c_perm

    def reset_nfe(self):
        self._nfe = 0

    @property
    def nfe(self):
        return self._nfe

    def _alpha(self, h, t):
        if self.alpha_mode in INITIAL_ALPHA_MODES:
            return initial_alpha(self, h, t)
        if self.alpha_mode == "uniform":
            B = h.size(0)
            L1 = self.max_order + 1
            return torch.full((B, L1), 1.0 / L1, device=h.device, dtype=h.dtype)
        if self.attention is not None:
            return self.attention(h, t)
        logits = self.fixed_log_alpha.unsqueeze(0).expand(h.size(0), -1)
        return torch.softmax(logits, dim=-1)

    def _path_integral(self, h, alpha):
        out = alpha[:, 0:1, None] * h
        p_k = h
        for k in range(1, self.max_order + 1):
            p_k = torch.bmm(self.a_norm, p_k)  # A~ * P_{k-1}
            out = out + alpha[:, k : k + 1, None] * p_k
        return out

    def _gate_gamma(self, h: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Node-wise gate γ_i from structure and/or feature terms."""
        B, N, _ = h.shape
        logit = self.gate_bias.expand(B, N)
        if self._needs_c:
            c = torch.einsum("bk,bkn->bn", alpha, self.diag_powers)  # [B, N]
            if self.gate_mode == "shuffle_c":
                if self.c_perm is None:
                    raise RuntimeError("shuffle_c requires c_perm from bind_graph")
                c = torch.gather(c, 1, self.c_perm)
            logit = logit + self.gate_a * c
        if self._needs_h:
            h_norm = torch.linalg.vector_norm(h, dim=-1)  # [B, N]
            logit = logit + self.gate_b * h_norm
        return torch.sigmoid(logit)

    def forward(self, t, h):
        if self.a_norm is None:
            raise RuntimeError("bind_graph(...) must be called before integration.")
        self._nfe += 1
        alpha = self._alpha(h, t)
        mh = self._path_integral(h, alpha)
        mh = self.activation(self.W(mh))

        if self.use_centrality_gate:
            gamma = self._gate_gamma(h, alpha)
            mh = gamma.unsqueeze(-1) * mh

        if self.decay > 0.0:
            mh = mh - self.decay * h
        return mh

class PIANOParticles(nn.Module):
    """End-to-end PIANO for per-sample-graph particle systems.

    Input  ``x_seq`` : ``[B, T_in, N, F]`` and ``adj`` ``[B, N, N]``.
    Output           : ``[B, T_out, N, F]``.
    """

    def __init__(
        self,
        input_frames: int = 10,
        output_frames: int = 20,
        in_features: int = 4,
        out_features: int = 4,
        latent_dim: int = 64,
        max_order: int = 3,
        ode_method: str = "rk4",
        integration_time: float = 1.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        attention_hidden: int = 64,
        decay: float = 0.0,
        encoder_hidden: int = 128,
        decoder_hidden: int = 128,
        alpha_mode: str = "ht",
        gate_mode: str = "full",
    ):
        super().__init__()
        self.input_frames = input_frames
        self.output_frames = output_frames
        self.max_order = max_order
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint

        self.encoder = MLPEncoder(
            in_features=input_frames * in_features, latent_dim=latent_dim, hidden_dim=encoder_hidden
        )
        self.decoder = MLPDecoder(
            latent_dim=latent_dim, out_frames=output_frames, out_per_frame=out_features, hidden_dim=decoder_hidden
        )
        self.ode_func = PIANOParticleVectorField(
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
            "integration_time", torch.tensor([0.0, float(integration_time)], dtype=torch.float32)
        )

    def forward(self, x_seq: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a_norm = normalize_adj_batched(adj)
        needs_c = self.ode_func._needs_c
        diag = diag_powers_batched(a_norm, self.max_order) if needs_c else None
        c_perm = None
        if self.ode_func.gate_mode == "shuffle_c":
            B, N, _ = a_norm.shape
            # One fixed permutation per sample for the whole ODE solve
            c_perm = torch.stack(
                [torch.randperm(N, device=a_norm.device) for _ in range(B)], dim=0
            )
        self.ode_func.bind_graph(a_norm, diag_powers=diag, c_perm=c_perm)
        self.ode_func.reset_nfe()

        h0 = self.encoder(x_seq)  # [B, N, D]
        t_eval = self.integration_time.to(h0.device)
        kw = dict(rtol=self.rtol, atol=self.atol, method=self.ode_method)
        with initial_alpha_scope(self.ode_func, h0, t_eval[0], adjoint=self.adjoint):
            if self.adjoint:
                traj = odeint_adjoint(self.ode_func, h0, t_eval, **kw)
            else:
                traj = odeint(self.ode_func, h0, t_eval, **kw)
        return self.decoder(traj[-1])  # [B, T_out, N, F]


def create_piano_particles_model(cfg: dict) -> "PIANOParticles":
    return PIANOParticles(
        input_frames=cfg.get("input_frames", 10),
        output_frames=cfg.get("output_frames", 20),
        in_features=cfg.get("in_features", 4),
        out_features=cfg.get("out_features", 4),
        latent_dim=cfg.get("latent_dim", 64),
        max_order=cfg.get("max_order", 3),
        ode_method=cfg.get("ode_method", "rk4"),
        integration_time=cfg.get("integration_time", 1.0),
        rtol=cfg.get("rtol", 1e-3),
        atol=cfg.get("atol", 1e-4),
        adjoint=cfg.get("adjoint", False),
        use_centrality_gate=cfg.get("use_centrality_gate", True),
        learn_alpha=cfg.get("learn_alpha", True),
        attention_hidden=cfg.get("attention_hidden", 64),
        decay=cfg.get("decay", 0.0),
        encoder_hidden=cfg.get("encoder_hidden", 128),
        decoder_hidden=cfg.get("decoder_hidden", 128),
        alpha_mode=cfg.get("alpha_mode", "ht"),
        gate_mode=cfg.get("gate_mode", "full"),
    )


# Backward-compatible aliases (legacy names -> PIANO).
AdaPIGODEParticles = PIANOParticles
ParticleODEFunc = PIANOParticleVectorField
create_adapigode_particles_model = create_piano_particles_model

__all__ = [
    "PIANOParticles",
    "PIANOParticleVectorField",
    "create_piano_particles_model",
    "AdaPIGODEParticles",
    "ParticleODEFunc",
    "create_adapigode_particles_model",
    "normalize_adj_batched",
    "diag_powers_batched",
]
