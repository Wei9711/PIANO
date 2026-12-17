"""Encoder / decoder modules for AdaPI-GODE.

The CNN versions are used for grid inputs (e.g. radar), and the MLP
versions are used for irregular sensor graphs (e.g. traffic, brain),
where the graph structure comes from a precomputed adjacency rather than
a KNN over a regular lattice.

All modules are deliberately lightweight (matching GADE's footprint) so
that the bulk of model capacity goes into the AdaPI-GODE block.
"""

from __future__ import annotations

import torch
from torch import nn


class CNNEncoder(nn.Module):
    """Two-stride conv encoder: T frames at HxW -> latent_dim x (H/4) x (W/4)."""

    def __init__(self, in_frames: int, latent_dim: int):
        super().__init__()
        mid_dim = max(16, latent_dim // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_frames, mid_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_dim, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNDecoder(nn.Module):
    """Two-stride conv-transpose decoder: latent_dim x h x w -> out_frames x H x W."""

    def __init__(self, latent_dim: int, out_frames: int):
        super().__init__()
        mid_dim = max(16, latent_dim // 2)
        out_mid = max(8, latent_dim // 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, mid_dim, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(mid_dim, out_mid, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(out_mid, out_frames, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPEncoder(nn.Module):
    """Per-node MLP encoder for sensor-graph inputs.

    Args:
        in_features: Total input features per node (T_in * F_in).
        latent_dim: Latent dim ``D`` (channels per node after encoding).
        hidden_dim: Hidden dim of the MLP (defaults to ``max(64, 2*latent_dim)``).

    Input shape:  ``[B, T_in, N, F_in]`` or ``[B, T_in, N]`` (single-feature).
    Output shape: ``[B, N, D]``.
    """

    def __init__(self, in_features: int, latent_dim: int, hidden_dim: int = 0):
        super().__init__()
        h = hidden_dim if hidden_dim > 0 else max(64, 2 * latent_dim)
        self.in_features = int(in_features)
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(in_features, h),
            nn.GELU(),
            nn.Linear(h, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(-1)  # [B, T, N] -> [B, T, N, 1]
        if x.dim() != 4:
            raise ValueError(
                f"MLPEncoder expects [B, T_in, N] or [B, T_in, N, F]; got {tuple(x.shape)}"
            )
        B, T, N, F = x.shape
        # [B, T, N, F] -> [B, N, T*F]
        x = x.permute(0, 2, 1, 3).reshape(B, N, T * F)
        if x.size(-1) != self.in_features:
            raise ValueError(
                f"Encoder expected in_features={self.in_features} but got "
                f"T_in*F={x.size(-1)} from input shape {tuple(x.shape)}"
            )
        return self.net(x)


class MLPDecoder(nn.Module):
    """Per-node MLP decoder for sensor-graph outputs.

    Args:
        latent_dim: Latent dim ``D`` (channels per node).
        out_features: Total output features per node (T_out * F_out).
        hidden_dim: Hidden dim of the MLP.
        out_frames: Number of output frames ``T_out``.
        out_per_frame: Features per output frame ``F_out``.

    Input shape: ``[B, N, D]``.
    Output shape: ``[B, T_out, N, F_out]``.
    """

    def __init__(
        self,
        latent_dim: int,
        out_frames: int,
        out_per_frame: int = 1,
        hidden_dim: int = 0,
    ):
        super().__init__()
        self.out_frames = int(out_frames)
        self.out_per_frame = int(out_per_frame)
        out_features = self.out_frames * self.out_per_frame
        h = hidden_dim if hidden_dim > 0 else max(64, 2 * latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h),
            nn.GELU(),
            nn.Linear(h, out_features),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 3:
            raise ValueError(
                f"MLPDecoder expects [B, N, D]; got {tuple(h.shape)}"
            )
        B, N, _ = h.shape
        y = self.net(h)  # [B, N, T_out*F_out]
        y = y.reshape(B, N, self.out_frames, self.out_per_frame)
        return y.permute(0, 2, 1, 3).contiguous()  # [B, T_out, N, F_out]


__all__ = ["CNNEncoder", "CNNDecoder", "MLPEncoder", "MLPDecoder"]
