"""Ocean and SEVIR forecast scores for a single model run."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

BatchPairs = Iterable[tuple[torch.Tensor, torch.Tensor]]


def _aligned_batches(batches: BatchPairs, ndim: int, channel: int):
    """Remove optional singleton channels and guard against broadcasting."""
    forecast_shape = None
    for pred, target in batches:
        if pred.ndim == ndim + 1:
            pred = pred.squeeze(channel)
        if target.ndim == ndim + 1:
            target = target.squeeze(channel)
        if pred.ndim != ndim or pred.shape != target.shape:
            raise ValueError(f"Invalid forecast shapes {pred.shape} and {target.shape}")
        if not pred.numel():
            raise ValueError("Forecast batches must be nonempty")
        if forecast_shape is None:
            forecast_shape = pred.shape[1:]
        elif pred.shape[1:] != forecast_shape:
            raise ValueError("Forecast shape changed between batches")
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            raise ValueError("Forecast values must be finite")
        yield pred, target
    if forecast_shape is None:
        raise ValueError("Expected at least one forecast batch")


@torch.no_grad()
def ocean_acc(batches: BatchPairs) -> dict[str, float | list[float]]:
    """Return Ocean ACC by lead and its mean over leads.

    Pass (prediction, target) batches of shape [B,T,N] or [B,T,N,1] on
    the retained ocean nodes. Compute an uncentered spatial cosine per
    sample and lead. Average samples within each batch, then give all
    batches equal weight, including a short final batch. A zero vector
    contributes zero. Keep the original batch boundaries for comparisons.
    """
    pairs = _aligned_batches(batches, ndim=3, channel=-1)
    for count, (pred, target) in enumerate(pairs, start=1):
        pred, target = pred.float(), target.float()
        dot = (pred * target).sum(dim=-1)
        norm = (pred.square().sum(dim=-1) * target.square().sum(dim=-1)).sqrt()
        per_lead = (dot / norm.clamp_min(1e-8)).mean(dim=0).cpu()
        if count == 1:
            total = torch.zeros_like(per_lead)
        total += per_lead
    acc = total / count
    return {"acc_per_lead": acc.tolist(), "acc_mean": acc.mean().item()}


@torch.no_grad()
def sevir_metrics(batches: BatchPairs) -> dict[str, float | int]:
    """Return window-split SEVIR MSE, global CSI and contingency counts.

    Pass (prediction, target) batches of normalized VIL with shape
    [B,T,H,W] or [B,T,1,H,W]. The raw MSE gives every batch equal
    weight. CSI uses strict exceedance of 0.5 and 0.7 and pools counts
    across all batches, pixels and leads before division. CSI is zero
    when neither field exceeds the threshold anywhere.
    """
    counts = {q: {"tp": 0, "fp": 0, "fn": 0} for q in (0.5, 0.7)}
    batch_mse = []
    for pred, target in _aligned_batches(batches, ndim=4, channel=2):
        # Match the float32 per-batch reduction used in the MSE evaluation.
        diff = pred.float().cpu().numpy() - target.float().cpu().numpy()
        batch_mse.append(float(np.mean(diff * diff)))
        for q, totals in counts.items():
            p, t = pred > q, target > q
            totals["tp"] += (p & t).sum().item()
            totals["fp"] += (p & ~t).sum().item()
            totals["fn"] += (~p & t).sum().item()

    result = {"mse": float(np.mean(batch_mse))}
    for q, totals in counts.items():
        denominator = sum(totals.values())
        result[f"csi_{q}_global"] = totals["tp"] / denominator if denominator else 0.0
        for name, value in totals.items():
            result[f"{name}_{q}"] = value
    return result
