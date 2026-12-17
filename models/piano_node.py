"""Scalar-gated PIANO for transductive node classification.

Reuses ``PIANOVectorField`` (same path controller + centrality gate as the
forecasting model). Hidden state is shaped ``[1, N, D]`` so the existing
batched sparse Horner operator applies without dense graph powers.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError as e:  # pragma: no cover
    raise ImportError("PIANO node classification requires torchdiffeq.") from e

from .adapigode import PIANOVectorField
from .initial_alpha import initial_alpha_scope
from .operators import precompute_diag_powers


class PIANONodeClassifier(nn.Module):
    """Encoder → continuous PIANO field → linear classifier."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        max_order: int = 3,
        integration_time: float = 1.0,
        ode_method: str = "rk4",
        rtol: float = 1e-3,
        atol: float = 1e-4,
        adjoint: bool = False,
        use_centrality_gate: bool = True,
        learn_alpha: bool = True,
        alpha_mode: str = "ht",
        gate_mode: str = "full",
        attention_hidden: int = 64,
        decay: float = 0.1,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.max_order = max_order
        self.ode_method = ode_method
        self.rtol = rtol
        self.atol = atol
        self.adjoint = adjoint
        self.dropout = dropout
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.ode_func = PIANOVectorField(
            latent_dim=hidden_dim,
            max_order=max_order,
            attention_hidden=attention_hidden,
            use_centrality_gate=use_centrality_gate,
            learn_alpha=learn_alpha,
            decay=decay,
            alpha_mode=alpha_mode,
            gate_mode=gate_mode,
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, float(integration_time)], dtype=torch.float32),
        )
        self._bound = False

    def bind_graph(
        self,
        a_sparse: torch.Tensor,
        diag_powers: Optional[torch.Tensor] = None,
        c_perm: Optional[torch.Tensor] = None,
    ) -> None:
        if diag_powers is None and self.ode_func.gate is not None:
            if getattr(self.ode_func.gate, "_needs_c", False):
                diag_powers = precompute_diag_powers(a_sparse, self.max_order)
        self.ode_func.bind_graph(a_sparse, diag_powers, c_perm)
        self._bound = True

    def set_pool_mask(self, pool_mask: Optional[torch.Tensor]) -> None:
        self.ode_func.set_pool_mask(pool_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._bound:
            raise RuntimeError("bind_graph(...) must be called before forward.")
        h = self.encoder(torch.dropout(x, self.dropout, self.training))
        h = torch.relu(h)
        h = h.unsqueeze(0)  # [1, N, D]
        self.ode_func.reset_nfe()
        t_eval = self.integration_time.to(device=x.device, dtype=h.dtype)
        solver = odeint_adjoint if self.adjoint else odeint
        kwargs = dict(method=self.ode_method)
        if self.ode_method not in {"euler", "rk4", "midpoint"}:
            kwargs.update(rtol=self.rtol, atol=self.atol)
        with initial_alpha_scope(self.ode_func, h, t_eval[0], adjoint=self.adjoint):
            h_T = solver(self.ode_func, h, t_eval, **kwargs)[-1]
        return self.classifier(torch.dropout(h_T.squeeze(0), self.dropout, self.training))

    def begin_alpha_trace(self) -> None:
        self.ode_func.reset_alpha_trace()
        self.ode_func._log_alpha = True

    def end_alpha_trace(self) -> list:
        self.ode_func._log_alpha = False
        return self.ode_func.alpha_trace()

    @property
    def nfe(self) -> int:
        return int(self.ode_func.nfe)


def create_piano_node_model(cfg: dict, in_dim: int, num_classes: int) -> PIANONodeClassifier:
    variant = str(cfg.get("variant", cfg.get("model", "piano"))).lower()
    max_order = int(cfg.get("max_order", 3))
    use_gate = bool(cfg.get("use_centrality_gate", True))
    learn_alpha = bool(cfg.get("learn_alpha", True))
    alpha_mode = str(cfg.get("alpha_mode", "ht"))
    if variant in {"piano-nogate", "piano_nogate", "nogate"}:
        use_gate = False
    elif variant in {"piano-fixed", "piano_fixed", "fixed_alpha", "fixed-alpha"}:
        learn_alpha = True
        alpha_mode = "fixed"
    elif variant in {"piano-onehop", "piano_onehop", "onehop", "one_hop"}:
        max_order = 1
    return PIANONodeClassifier(
        in_dim=in_dim,
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        num_classes=num_classes,
        max_order=max_order,
        integration_time=float(cfg.get("integration_time", 1.0)),
        ode_method=str(cfg.get("ode_method", "rk4")),
        rtol=float(cfg.get("rtol", 1e-3)),
        atol=float(cfg.get("atol", 1e-4)),
        adjoint=bool(cfg.get("adjoint", False)),
        use_centrality_gate=use_gate,
        learn_alpha=learn_alpha,
        alpha_mode=alpha_mode,
        gate_mode=str(cfg.get("gate_mode", "full")),
        attention_hidden=int(cfg.get("attention_hidden", 64)),
        decay=float(cfg.get("decay", 0.1)),
        dropout=float(cfg.get("dropout", 0.5)),
    )


__all__ = ["PIANONodeClassifier", "create_piano_node_model"]
