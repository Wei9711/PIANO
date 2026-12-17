"""Train and evaluate PIANO on Graph-wave-Scale or known-graph Springs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import graph_wave
from data.springs import simulate_springs
from models import (
    build_adjacency_from_edges,
    create_piano_graph_model,
    create_piano_particles_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["wave", "springs"])
    parser.add_argument("--smoke", action="store_true", help="Two training batches, one epoch")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42, help="Training seed and Springs data seed")
    parser.add_argument("--solver", choices=["rk4", "dopri5"], default="rk4",
                        help="ODE solver (default: one RK4 step)")
    parser.add_argument("--selection", choices=["last", "best"], default="last",
                        help="Test the last epoch or the best validation epoch (default: last)")
    parser.add_argument("--alpha-mode", default="ht",
                        choices=["ht", "h", "t", "h0", "h0t", "fixed", "uniform", "boltzmann"])
    parser.add_argument("--spring-k", type=float, choices=[0.1, 1.0], help="Springs stiffness (default 0.1)")
    parser.add_argument("--wave-archive", type=Path, help="Existing standardised Graph-wave-Scale NPZ")
    parser.add_argument("--output", type=Path, help="Save configuration and metrics to a new JSON file")
    args = parser.parse_args()
    if args.task == "wave" and args.spring_k is not None:
        parser.error("--spring-k requires --task springs")
    if args.task == "springs" and args.spring_k is None:
        args.spring_k = 0.1
    if args.wave_archive and (args.task != "wave" or args.smoke):
        parser.error("--wave-archive requires --task wave without --smoke")
    if args.wave_archive and not args.wave_archive.is_file():
        parser.error("Wave archive does not exist")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32)")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new path")
    return args


def create_datasets(args):
    """Return train, validation and test sets and the data source."""
    graphs = [(), (), ()]
    if args.wave_archive:
        features = [torch.from_numpy(x) for x in graph_wave.load_scale_archive(args.wave_archive)]
        source = "user-supplied Scale archive"
    elif args.task == "wave" and not args.smoke:
        features = [torch.from_numpy(x) for x in graph_wave.load_scale_recipe()]
        source = "reconstructed Scale trajectories from original shared-support split metadata"
    elif args.task == "wave":
        sizes = (24, 6, 6)
        source = "small simulated Scale families (smoke test, data seed 42)"
        features = [torch.from_numpy(graph_wave.simulate_scale(n, 42 + i)) for i, n in enumerate(sizes)]
    else:
        sizes = (16, 4, 4) if args.smoke else (8000, 1000, 1000)
        source = "simulated Springs"
        features = []
        for i, n in enumerate(sizes):
            pos, vel, adj = simulate_springs(n, k=args.spring_k, seed=args.seed + i)
            features.append(torch.from_numpy(np.concatenate([pos, vel], axis=-1)))
            graphs[i] = (torch.from_numpy(adj),)

    if args.task == "springs" or args.smoke:
        flat = features[0].flatten(0, 2)
        mean, std = flat.mean(0), flat.std(0) + 1e-6
        for x in features:
            x.sub_(mean).div_(std)

    datasets = [TensorDataset(x[:, :10], x[:, 10:], *adj) for x, adj in zip(features, graphs)]
    return datasets, source


def create_model(args):
    springs = args.task == "springs"
    config = dict(
        input_frames=10, output_frames=20, in_features=4 if springs else 2,
        out_features=4 if springs else 2, latent_dim=64, max_order=8,
        encoder_hidden=128, decoder_hidden=128, attention_hidden=64,
        learn_alpha=args.alpha_mode not in {"boltzmann", "uniform"}, alpha_mode=args.alpha_mode,
        use_centrality_gate=springs, gate_mode="full" if springs else "off",
        integration_time=0.5 if springs else 1.0, ode_method=args.solver,
        adjoint=False, rtol=1e-3, atol=1e-4, decay=0.0,
    )
    if springs:
        model = create_piano_particles_model(config).to(args.device)
    else:
        model = create_piano_graph_model(config, graph_wave.NODES).to(args.device)
        edges = torch.from_numpy(np.stack(np.nonzero(graph_wave.distances() == 1)))
        with torch.sparse.check_sparse_tensor_invariants():
            adjacency = build_adjacency_from_edges(edges, num_nodes=graph_wave.NODES)
        model.bind_graph(adjacency.to(args.device))
    return model, config


def squared_errors(model, batch, device):
    history, target, *graphs = [tensor.to(device) for tensor in batch]
    return (model(history, *graphs) - target).square()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    batch_mse = 0.0
    horizon_total = torch.zeros(20, device=device)
    for batch in loader:
        errors = squared_errors(model, batch, device)
        batch_mse += errors.mean().item()
        horizon_total += errors.mean(dim=(2, 3)).sum(dim=0)
    per_horizon = horizon_total / len(loader.dataset)
    if not torch.isfinite(per_horizon).all():
        raise FloatingPointError("Non-finite evaluation error")
    return dict(batch_mse=batch_mse / len(loader), sample_mse=per_horizon.mean().item(),
                per_horizon_mse=per_horizon.tolist())


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.smoke and args.device == "cpu":
        torch.set_num_threads(1)
    epochs = 1 if args.smoke else 40
    batch_size = (12 if args.task == "wave" else 8) if args.smoke else 64

    print(f"Preparing {args.task} on {args.device}", flush=True)
    datasets, source = create_datasets(args)
    sizes = [len(ds) for ds in datasets]
    train, val, test = [
        DataLoader(ds, batch_size=batch_size, shuffle=i == 0, drop_last=i == 0)
        for i, ds in enumerate(datasets)
    ]
    model, config = create_model(args)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{source} | splits {sizes} | {trainable:,} trainable parameters | {args.solver}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            loss = squared_errors(model, batch, args.device).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training error")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        train_mse = total / len(train)
        val_mse = evaluate(model, val, args.device)["batch_mse"]
        scheduler.step()
        history.append(dict(epoch=epoch, train_mse=train_mse, val_mse=val_mse))
        if not np.isfinite(val_mse):
            raise FloatingPointError("Non-finite validation error")
        if args.selection == "best" and val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        print(f"Epoch {epoch}/{epochs} | train MSE {train_mse:.7g} | val MSE {val_mse:.7g}", flush=True)

    selected = epochs
    if args.selection == "best":
        model.load_state_dict(best_state)
        selected = best_epoch
    metrics = evaluate(model, test, args.device)
    print(f"Epoch {selected} | test batch MSE {metrics['batch_mse']:.7g} | "
          f"test sample MSE {metrics['sample_mse']:.7g}")

    if args.output:
        report = dict(task=args.task, source=source, smoke=args.smoke, device=args.device,
                      seed=args.seed, spring_k=args.spring_k, sizes=sizes, batch_size=batch_size,
                      model=config, trainable=trainable, epochs=epochs, history=history,
                      selection=args.selection, selected_epoch=selected, test=metrics)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
