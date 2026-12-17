"""Train PIANO on the original PubMed splits with python -m benchmarks.pubmed."""

import argparse
import random
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

from models import build_adjacency_from_edges, create_piano_node_model, precompute_diag_powers


SPLIT_SEEDS = (42, 1, 2, 3, 7, 5, 11, 13, 17, 23)
MODEL = dict(
    hidden_dim=64,
    max_order=3,
    integration_time=1.0,
    ode_method="rk4",
    adjoint=False,
    alpha_mode="ht",
    learn_alpha=True,
    attention_hidden=64,
    decay=0.1,
    dropout=0.5,
)


def load_pubmed(root: Path):
    """Use the Planetoid features and all ten fixed Geom-GCN masks."""
    try:
        from torch_geometric.datasets import Planetoid
    except ModuleNotFoundError as exc:
        if exc.name != "torch_geometric":
            raise
        raise SystemExit("Install the data loader with python -m pip install torch-geometric") from exc

    data = Planetoid(root=str(root.expanduser()), name="PubMed", split="geom-gcn")[0]
    masks = (data.train_mask, data.val_mask, data.test_mask)
    if data.x.shape != (19717, 500) or any(mask.shape != (19717, 10) for mask in masks):
        raise ValueError("Expected PubMed features and ten Geom-GCN splits. Check --root.")
    for mask, size in zip(masks, (9463, 6310, 3944)):
        if not torch.all(mask.sum(dim=0) == size):
            raise ValueError("PubMed split sizes differ from the original protocol.")
    if not torch.all(sum(mask.int() for mask in masks) == 1):
        raise ValueError("Every node must belong to exactly one partition per split.")
    return data


def accuracy(logits, labels, mask):
    return (logits[mask].argmax(dim=-1) == labels[mask]).float().mean().item()


def train_split(data, adjacency, signature, split, gate, epochs):
    """Fit one model and evaluate the earliest validation maximum on the test nodes."""
    seed = SPLIT_SEEDS[split]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = data.train_mask[:, split]
    val = data.val_mask[:, split]
    test = data.test_mask[:, split]
    x, y = data.x.float(), data.y.long()
    model = create_piano_node_model(
        dict(MODEL, gate_mode=gate), in_dim=x.size(1), num_classes=3
    ).to(x.device)
    model.bind_graph(adjacency, signature)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_val = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x)[train], y[train])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at split {split}, epoch {epoch}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            score = accuracy(model(x), y, val)
        if score > best_val:
            best_val, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= 50:
            break

    model.load_state_dict(best_state)
    with torch.no_grad():
        test_acc = accuracy(model(x), y, test)
    print(f"split={split} seed={seed} gate={gate} best_epoch={best_epoch} "
          f"validation={best_val:.6f} test={test_acc:.6f}", flush=True)
    return test_acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / ".cache" / "piano" / "Planetoid")
    parser.add_argument("--split", choices=[str(i) for i in range(10)] + ["all"], default="0")
    parser.add_argument("--gate", choices=["full", "off"], default="full")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")

    data = load_pubmed(args.root)
    adjacency = build_adjacency_from_edges(data.edge_index, data.num_nodes)
    signature = None
    if args.gate == "full":
        signature = precompute_diag_powers(adjacency, MODEL["max_order"]).to(args.device)
    data = data.to(args.device)
    adjacency = adjacency.to(args.device)
    splits = range(len(SPLIT_SEEDS)) if args.split == "all" else [int(args.split)]
    scores = [
        train_split(data, adjacency, signature, split, args.gate, args.epochs)
        for split in splits
    ]
    if len(scores) > 1:
        print(f"Test accuracy over {len(scores)} splits, mean={mean(scores):.6f} "
              f"sample_sd={stdev(scores):.6f}")


if __name__ == "__main__":
    main()
