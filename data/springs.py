"""Springs simulator from the original PIANO experiments.

Each trajectory has its own undirected, binary interaction graph A. Positions
evolve in a 2-D elastic box under Hookean forces -k (D - A) x, where D is the
diagonal degree matrix. The model receives A along with the observed history.
The setup follows Kipf et al., Neural Relational Inference (2018).
"""

from typing import Tuple

import numpy as np


def _sample_graphs(num_sims: int, n_balls: int, edge_prob: float, rng) -> np.ndarray:
    """Return ``[B, N, N]`` symmetric 0/1 adjacencies (no self-loops)."""
    tri = rng.random((num_sims, n_balls, n_balls)) < edge_prob
    tri = np.tril(tri, -1).astype(np.float32)
    A = tri + np.transpose(tri, (0, 2, 1))
    return A


def simulate_springs(
    num_sims: int,
    n_balls: int = 10,
    edge_prob: float = 0.3,
    n_frames: int = 30,
    sample_freq: int = 100,
    dt: float = 0.001,
    k: float = 0.1,
    box_size: float = 5.0,
    loc_std: float = 0.5,
    vel_norm: float = 0.5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised NRI-style spring simulation.

    Returns ``(loc, vel, edges)`` with ``loc``/``vel`` of shape
    ``[B, n_frames, N, 2]`` and ``edges`` of shape ``[B, N, N]``.
    """
    rng = np.random.default_rng(seed)
    B, N = num_sims, n_balls
    edges = _sample_graphs(B, N, edge_prob, rng)
    deg = edges.sum(axis=-1)  # [B, N]

    loc = rng.normal(0.0, loc_std, size=(B, N, 2)).astype(np.float32)
    vel = rng.normal(0.0, 1.0, size=(B, N, 2)).astype(np.float32)
    speed = np.sqrt((vel ** 2).sum(axis=-1, keepdims=True)) + 1e-8
    vel = vel * (vel_norm / speed)

    def force(x):  # F = -k (D-A) x, batched
        return -k * (deg[..., None] * x - np.einsum("bij,bjd->bid", edges, x))

    def clamp(x, v):
        over = x > box_size
        x = np.where(over, 2 * box_size - x, x)
        v = np.where(over, -np.abs(v), v)
        under = x < -box_size
        x = np.where(under, -2 * box_size - x, x)
        v = np.where(under, np.abs(v), v)
        return x, v

    loc, vel = clamp(loc, vel)
    locs = np.empty((B, n_frames, N, 2), dtype=np.float32)
    vels = np.empty((B, n_frames, N, 2), dtype=np.float32)

    frame = 0
    total = n_frames * sample_freq
    F = force(loc)
    for s in range(total):
        vel = vel + dt * F          # semi-implicit (symplectic) Euler
        loc = loc + dt * vel
        loc, vel = clamp(loc, vel)
        F = force(loc)
        if s % sample_freq == 0 and frame < n_frames:
            locs[:, frame] = loc
            vels[:, frame] = vel
            frame += 1
    return locs, vels, edges
