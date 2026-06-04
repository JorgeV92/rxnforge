"""Shared training utilities."""

from __future__ import annotations

import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve auto/cuda/mps/cpu into a torch device."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)
