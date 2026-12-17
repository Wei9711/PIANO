"""Run one CPU optimization step with PIANO on a synthetic diffusion sequence.

From the repository root, run `python -m examples.synthetic_graph`.
"""

import torch
from torch.nn.functional import mse_loss

from models import PIANOGraph, build_adjacency_from_edges


def main() -> None:
    torch.manual_seed(7)

    # A six-node path with a shortcut. The helper symmetrizes these edges,
    # adds self-loops and returns a normalized sparse adjacency matrix.
    edges = torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 3, 4, 5, 4]])
    nodes = 6
    with torch.sparse.check_sparse_tensor_invariants():
        adjacency = build_adjacency_from_edges(edges, nodes)

    # Each column evolves independently under the same diffusion.
    states = [torch.randn(nodes, 8)]
    for _ in range(4):
        states.append(torch.sparse.mm(adjacency, states[-1]))
    sequence = torch.stack(states, dim=1).transpose(0, 2).unsqueeze(-1)
    history, target = sequence[:, :3], sequence[:, 3:]  # [batch, time, nodes, features]

    model = PIANOGraph(
        num_nodes=nodes,
        input_frames=3,
        output_frames=2,
        in_features=1,
        out_features=1,
        latent_dim=16,
        max_order=3,
        alpha_mode="ht",
        gate_mode="full",
        ode_method="rk4",
    )
    model.bind_graph(adjacency)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(history)
    loss = mse_loss(prediction, target)
    loss.backward()
    optimizer.step()
    print(f"Forecast shape: {tuple(prediction.shape)}")
    print(f"Vector field evaluations: {model.ode_func.nfe}")
    print(f"Training MSE before the update: {loss.item():.6f}")


if __name__ == "__main__":
    main()
