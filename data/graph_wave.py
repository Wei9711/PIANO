"""Reconstruction of Graph-wave-Scale from the paper and calibration record.

The simulator varies the range of direct interactions. The forecasting
model only receives the one-hop graph and the two observed field channels.
The bundled recipe preserves the original family ordering and train-set
normalisation. The simulated fields can differ by floating-point roundoff.
"""

import json
from pathlib import Path

import numpy as np


RHO = (1.0, 2.0, 4.0)
NODES = 64
SIZES = (7998, 999, 999)


def distances() -> np.ndarray:
    """Shortest path distances on C_64(1, 2), with ring steps of size 1 or 2."""
    nodes = np.arange(NODES)
    gap = np.abs(nodes[:, None] - nodes)
    return (np.minimum(gap, NODES - gap) + 1) // 2


def scale_operators() -> np.ndarray:
    """Return the three I - P_rho operators built from row-normalised shells."""
    distance = distances()
    radii = np.arange(1, distance.max() + 1)
    shells = distance == radii[:, None, None]
    shells = shells / shells.sum(axis=-1, keepdims=True)
    log_weights = -0.5 * ((radii - np.asarray(RHO)[:, None]) / 0.75) ** 2
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return np.eye(NODES) - np.einsum("br,rij->bij", weights, shells)


def reference_pulses() -> np.ndarray:
    """Simulate a positive pulse at node zero, one trajectory per scale."""
    operators = scale_operators()
    initial = np.exp(-0.5 * (distances()[0] / 1.25) ** 2)
    u = np.tile(initial, (len(RHO), 1)).astype(np.float32)
    v = np.zeros_like(u)
    dt, sample_freq, frames = 0.005, 20, 30
    result = np.empty((len(RHO), frames, NODES, 2), dtype=np.float32)
    # Follow the graph-wave simulator's symplectic Euler convention.
    # Frame zero is recorded after the first step, then every 20 steps.
    for step in range(frames * sample_freq):
        acceleration = -np.einsum("bij,bj->bi", operators, u) - 0.02 * v
        v += dt * acceleration.astype(np.float32)
        u += dt * v
        if step % sample_freq == 0:
            result[:, step // sample_freq] = np.stack([u, v], axis=-1)
    return result


def _expand_families(pulses: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    # The field equation is linear and the graph is circulant. Rotating
    # and signing each reference pulse yields the chosen source and sign.
    result = np.empty((len(pairs), *pulses.shape), dtype=np.float32)
    for i, (source, sign) in enumerate(pairs):
        result[i] = np.roll(pulses, int(source), axis=2) * float(sign)
    return result.reshape(-1, *pulses.shape[1:])


def simulate_scale(count: int, seed: int) -> np.ndarray:
    """Sample fresh, unnormalised trajectories in matched triples of scales."""
    if count < 3 or count % len(RHO):
        raise ValueError("Scale requires a positive multiple of three trajectories")
    rng = np.random.default_rng(seed)
    families = count // len(RHO)
    sources = rng.integers(NODES, size=families)
    signs = rng.choice([-1.0, 1.0], size=families)
    return _expand_families(reference_pulses(), np.column_stack([sources, signs]))


def load_scale_recipe() -> list[np.ndarray]:
    """Regenerate the standardised train, validation and test splits.

    Each [source, sign] entry generates three consecutive trajectories with
    rho = 1, 2, 4. The original shared-support protocol permits repeated
    families both within a split and across splits.
    """
    recipe = json.loads(Path(__file__).with_name("wave_split.json").read_text())
    mean = np.asarray(recipe["mean"], dtype=np.float32)
    std = np.asarray(recipe["std"], dtype=np.float32)
    if mean.shape != (2,) or std.shape != (2,) or not np.all(std > 0):
        raise ValueError("Expected two channel means and positive standard deviations")
    pulses = reference_pulses()
    splits = []
    for split, size in zip(("train", "val", "test"), SIZES):
        pairs = np.asarray(recipe[split])
        if (pairs.shape != (size // len(RHO), 2)
                or not np.issubdtype(pairs.dtype, np.integer)
                or np.any((pairs[:, 0] < 0) | (pairs[:, 0] >= NODES))
                or not np.all(np.abs(pairs[:, 1]) == 1)):
            raise ValueError(f"Invalid {split} source/sign recipe")
        features = _expand_families(pulses, pairs)
        features -= mean
        features /= std
        splits.append(features)
    return splits


def load_scale_archive(path: Path) -> list[np.ndarray]:
    """Read the original, already standardised Scale splits without unpickling."""
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["adj"], distances() == 1):
            raise ValueError("Expected the base circulant graph C_64(1, 2)")
        arrays = []
        for split, size in zip(("train", "val", "test"), SIZES):
            key = f"{split}_rhos"
            if key not in archive:
                raise ValueError(f"Missing {key}. Supply a Scale archive, not Speed.")
            levels, counts = np.unique(archive[key], return_counts=True)
            if not np.array_equal(levels, RHO) or not np.all(counts == size // 3):
                raise ValueError(f"Expected balanced Scale regimes in {split}")
            features = np.asarray(archive[split], dtype=np.float32)
            if features.shape != (size, 30, NODES, 2) or not np.isfinite(features).all():
                raise ValueError(f"Invalid {split} feature shape or non-finite values")
            arrays.append(features)
    return arrays


def check_calibration() -> None:
    """Compare simulator diagnostics with the original Scale calibration."""
    eigenvalue = np.linalg.eigvalsh(scale_operators()).max()
    np.testing.assert_allclose(eigenvalue, 1.8089005958575894, rtol=1e-10)
    print(f"Largest eigenvalue of I - P across scales = {eigenvalue:.10f}")
    pulses = reference_pulses()
    distances_from_source = distances()[0]
    for frame, expected in [(9, [2, 2, 4]), (29, [4, 5, 8])]:
        energy = np.square(pulses[:, frame].astype(np.float64)).sum(axis=-1)
        radii = []
        for row in energy:
            shell_energy = np.bincount(distances_from_source, weights=row)
            radii.append(int(np.searchsorted(np.cumsum(shell_energy), 0.9 * row.sum())))
        np.testing.assert_array_equal(radii, expected)
        print(f"Frame {frame + 1} | 90%-energy radii {radii} at scales {RHO}")


if __name__ == "__main__":
    check_calibration()
