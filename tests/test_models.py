"""Exercise the public model interfaces using tiny CPU-only graphs."""

import pytest
import torch

from models import (
    PIANOStaticGraph,
    build_adjacency_from_edges,
    create_matched_graph_model,
    create_matched_particles_model,
    create_piano_graph_model,
    create_piano_node_model,
    create_piano_particles_model,
)

EDGES = torch.tensor([[0, 1, 1, 2], [1, 2, 3, 3]])
CONFIG = dict(
    input_frames=3,
    output_frames=2,
    in_features=2,
    out_features=2,
    latent_dim=8,
    max_order=3,
    ode_method="rk4",
)


@pytest.mark.parametrize("mode, calls", [("ht", 4), ("h0", 1), ("h0t", 4)])
def test_controller_inputs_and_gradients(mode, calls):
    """One RK4 step evaluates the field four times, with three controller policies."""
    torch.manual_seed(7)
    model = create_piano_graph_model(dict(CONFIG, alpha_mode=mode), num_nodes=4)
    model.bind_graph(build_adjacency_from_edges(EDGES, 4))
    field = model.ode_func
    inputs = []

    def capture(module, args):
        h, t = args
        inputs.append((h.detach().clone(), t.item()))

    handle = field.attention.register_forward_pre_hook(capture)
    try:
        y = model(torch.randn(2, 3, 4, 2))
    finally:
        handle.remove()

    assert y.shape == (2, 2, 4, 2)
    assert field.nfe == 4
    assert len(inputs) == calls
    assert inputs[0][1] == 0.0
    if mode != "h0":
        assert inputs[-1][1] == pytest.approx(1.0)
    if mode == "h0t":
        for h, _ in inputs[1:]:
            torch.testing.assert_close(h, inputs[0][0])
    if mode == "ht":
        assert not torch.equal(inputs[0][0], inputs[-1][0])
    assert field._initial_state is None and field._initial_alpha is None

    y.square().mean().backward()
    for block in (model.encoder, field.attention, field.W, field.gate, model.decoder):
        grads = [p.grad for p in block.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)


def test_particle_batch_matches_independent_graph_solves():
    torch.manual_seed(7)
    model = create_piano_particles_model(dict(CONFIG, alpha_mode="h0t")).eval()
    x = torch.randn(2, 3, 4, 2)
    adj = torch.zeros(2, 4, 4)
    adj[0, EDGES[0], EDGES[1]] = 1
    adj[1, 0, 1:] = 1
    adj = adj + adj.transpose(-1, -2)
    y = model(x, adj)
    single = [model(x[i:i+1], adj[i:i+1]) for i in range(2)]
    assert y.shape == (2, 2, 4, 2)
    torch.testing.assert_close(y, torch.cat(single))
    y.square().mean().backward()
    assert model.ode_func.gate_a.grad.abs() > 0


def test_node_logits_are_permutation_equivariant():
    torch.manual_seed(7)
    model = create_piano_node_model({"hidden_dim": 8}, in_dim=3, num_classes=2).eval()
    x = torch.randn(4, 3)
    model.bind_graph(build_adjacency_from_edges(EDGES, 4))
    y = model(x)
    assert y.shape == (4, 2)
    perm = torch.tensor([1, 3, 0, 2])
    model.bind_graph(build_adjacency_from_edges(perm.argsort()[EDGES], 4))
    torch.testing.assert_close(model(x[perm]), y[perm])


def test_graph_property_pooling_does_not_mix_graphs():
    torch.manual_seed(7)
    model = PIANOStaticGraph(latent_dim=8, max_order=2).eval()
    atoms = torch.tensor([0, 1, 0, 2, 2, 1, 0, 1])
    graphs = torch.arange(2).repeat_interleave(4)
    edges = torch.cat((EDGES, EDGES + 4), dim=1)
    y = model(atoms, edges, graphs)
    assert y.shape == (2, 1)
    independent = model(atoms[:4], EDGES, graphs[:4])
    torch.testing.assert_close(y[:1], independent)


@pytest.mark.parametrize("kind", ["one_hop", "grand_nl", "hope"])
def test_matched_controls(kind):
    cfg = dict(CONFIG, ode_kind=kind)
    x = torch.randn(2, 3, 4, 2)
    graph = create_matched_graph_model(cfg, num_nodes=4)
    graph.bind_graph(build_adjacency_from_edges(EDGES, 4))
    particles = create_matched_particles_model(cfg)
    adjacency = torch.ones(2, 4, 4) - torch.eye(4)
    for y in (graph(x), particles(x, adjacency)):
        assert y.shape == (2, 2, 4, 2)
        assert torch.isfinite(y).all()
