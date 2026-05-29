"""Graph-level pooling utilities."""

from __future__ import annotations

import torch
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool


def pool_graph_embeddings(
    x: torch.Tensor,
    batch: torch.Tensor,
    readout: str = "mean",
) -> torch.Tensor:
    """Pool node embeddings into graph embeddings."""
    if readout == "mean":
        return global_mean_pool(x, batch)
    if readout == "add":
        return global_add_pool(x, batch)
    if readout == "max":
        return global_max_pool(x, batch)
    raise ValueError(f"unknown readout '{readout}'. Expected mean, add, or max.")
