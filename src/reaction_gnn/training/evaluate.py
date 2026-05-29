"""Evaluation helpers for trained reaction GNN checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch_geometric.loader import DataLoader

from reaction_gnn.data.dataset import ReactionGraphDataset
from reaction_gnn.models.gnn import build_model
from reaction_gnn.training.metrics import compute_fingerprint_metrics
from reaction_gnn.training.utils import resolve_device


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model over a dataloader."""
    model.eval()
    totals = {"bce": 0.0, "bit_accuracy": 0.0, "tanimoto": 0.0}
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        target = batch.y.float().view_as(logits)
        metrics = compute_fingerprint_metrics(logits, target)
        num_graphs = batch.num_graphs
        total_graphs += num_graphs
        for key in totals:
            totals[key] += metrics[key] * num_graphs

    return {key: value / max(total_graphs, 1) for key, value in totals.items()}


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split: str = "test",
    batch_size: int | None = None,
    limit: int | None = None,
    device: str = "auto",
) -> dict[str, float]:
    """Load a checkpoint and evaluate it on a processed/raw split."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config: dict[str, Any] = checkpoint.get("config", {})
    data_config = config.get("data", {})
    training_config = config.get("training", {})

    dataset = ReactionGraphDataset(
        root=data_config.get("root", "data"),
        split=split,
        limit=limit if limit is not None else data_config.get("limit"),
        fingerprint_size=data_config.get("fingerprint_size", 2048),
        fingerprint_radius=data_config.get("fingerprint_radius", 2),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size or training_config.get("batch_size", 64),
        shuffle=False,
    )

    resolved_device = resolve_device(device)
    model = build_model(
        checkpoint["model_type"],
        **checkpoint["model_kwargs"],
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])

    return evaluate_model(model, loader, resolved_device)
