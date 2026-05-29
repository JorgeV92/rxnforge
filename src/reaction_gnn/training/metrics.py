"""Metrics for product fingerprint prediction."""

from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.no_grad()
def compute_fingerprint_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute BCE, bit accuracy, and Tanimoto similarity."""
    target = target.float()
    probabilities = torch.sigmoid(logits)
    predicted_bits = (probabilities >= threshold).float()
    target_bits = (target >= 0.5).float()

    bce = F.binary_cross_entropy_with_logits(logits, target).item()
    bit_accuracy = (predicted_bits == target_bits).float().mean().item()

    intersection = (predicted_bits * target_bits).sum(dim=1)
    union = ((predicted_bits + target_bits) > 0).float().sum(dim=1)
    tanimoto = torch.where(union > 0, intersection / union, torch.ones_like(union)).mean().item()

    return {
        "bce": bce,
        "bit_accuracy": bit_accuracy,
        "tanimoto": tanimoto,
    }
