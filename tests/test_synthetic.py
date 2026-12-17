"""Check physical calibration, graph construction and the controlled run settings."""

from types import SimpleNamespace

import numpy as np
import pytest

from data import graph_wave
from data.springs import simulate_springs
from train_synthetic import create_datasets, create_model


def test_scale_calibration_and_symmetry():
    graph_wave.check_calibration()
    operators = graph_wave.scale_operators()
    np.testing.assert_allclose(operators, operators.transpose(0, 2, 1), atol=1e-12)
    np.testing.assert_allclose(operators.sum(axis=-1), 0, atol=1e-12)
    assert np.all((graph_wave.distances() == 1).sum(axis=1) == 4)


def test_wave_generator_requires_whole_families():
    with pytest.raises(ValueError):
        graph_wave.simulate_scale(5, 0)
    first = graph_wave.simulate_scale(6, 17)
    np.testing.assert_array_equal(first, graph_wave.simulate_scale(6, 17))
    assert first.shape == (6, 30, 64, 2)
    assert not np.array_equal(first[0], first[1])


def test_wave_split_order_and_normalization():
    splits = graph_wave.load_scale_recipe()
    assert [x.shape for x in splits] == [(n, 30, 64, 2) for n in (7998, 999, 999)]
    last_values = np.stack([x[-1, -1, -1] for x in splits])
    np.testing.assert_allclose(last_values, [
        [-0.3244062, -0.2208373], [1.1201996, 1.1739644], [0.2849593, 0.5755842],
    ], atol=2e-6)
    np.testing.assert_allclose(splits[0].mean(axis=(0, 1, 2), dtype=np.float64), 0, atol=1e-6)


def test_particle_graphs_are_undirected_and_have_no_self_loops():
    loc, vel, edges = simulate_springs(6, n_frames=3, sample_freq=2, seed=7)
    assert np.isfinite(vel).all() and np.abs(loc).max() <= 5
    assert loc.shape == vel.shape == (6, 3, 10, 2)
    np.testing.assert_array_equal(edges, edges.transpose(0, 2, 1))
    assert not np.diagonal(edges, axis1=1, axis2=2).any()
    assert np.unique(edges, axis=0).shape[0] > 1


@pytest.mark.parametrize("task,parameters,nodes,channels", [
    ("wave", 33393, 64, 2),
    ("springs", 41116, 10, 4),
])
def test_controlled_model_and_training_normalization(task, parameters, nodes, channels):
    args = SimpleNamespace(task=task, seed=42, smoke=True, wave_archive=None, spring_k=0.1,
                           device="cpu", alpha_mode="ht", solver="rk4")
    model, _ = create_model(args)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == parameters
    splits, _ = create_datasets(args)
    x, y = splits[0].tensors[:2]
    assert x.shape[1:] == (10, nodes, channels)
    assert y.shape[1:] == (20, nodes, channels)
    values = np.concatenate((x.numpy(), y.numpy()), axis=1)
    np.testing.assert_allclose(values.mean(axis=(0, 1, 2), dtype=np.float64), 0, atol=1e-5)
    np.testing.assert_allclose(values.std(axis=(0, 1, 2), ddof=1, dtype=np.float64), 1, atol=1e-4)
