"""Training loop for baseline product fingerprint prediction."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch_geometric.loader import DataLoader

from reaction_gnn.data.dataset import ReactionGraphDataset
from reaction_gnn.models.gnn import build_model
from reaction_gnn.training.evaluate import evaluate_model
from reaction_gnn.training.metrics import compute_fingerprint_metrics
from reaction_gnn.training.utils import resolve_device


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_from_config(
    config_path: str | Path,
    batch_size: int | None = None,
    epochs: int | None = None,
    learning_rate: float | None = None,
    hidden_dim: int | None = None,
    model_type: str | None = None,
    device: str | None = None,
) -> Path:
    """Train a baseline model from a YAML config and return the best checkpoint path."""
    config = load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]

    if batch_size is not None:
        training_config["batch_size"] = batch_size
    if epochs is not None:
        training_config["epochs"] = epochs
    if learning_rate is not None:
        training_config["learning_rate"] = learning_rate
    if hidden_dim is not None:
        model_config["hidden_dim"] = hidden_dim
    if model_type is not None:
        model_config["type"] = model_type
    if device is not None:
        training_config["device"] = device

    train_dataset = ReactionGraphDataset(
        root=data_config.get("root", "data"),
        split=data_config.get("train_split", "train"),
        limit=data_config.get("limit"),
        fingerprint_size=data_config.get("fingerprint_size", 2048),
        fingerprint_radius=data_config.get("fingerprint_radius", 2),
    )
    valid_dataset = ReactionGraphDataset(
        root=data_config.get("root", "data"),
        split=data_config.get("valid_split", "valid"),
        limit=data_config.get("limit"),
        fingerprint_size=data_config.get("fingerprint_size", 2048),
        fingerprint_radius=data_config.get("fingerprint_radius", 2),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.get("batch_size", 64),
        shuffle=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=training_config.get("batch_size", 64),
        shuffle=False,
    )

    sample = train_dataset[0]
    model_kwargs = {
        "in_channels": sample.num_node_features,
        "output_dim": sample.y.size(-1),
        "hidden_dim": model_config.get("hidden_dim", 128),
        "num_layers": model_config.get("num_layers", 3),
        "dropout": model_config.get("dropout", 0.1),
        "readout": model_config.get("readout", "mean"),
        "edge_dim": sample.edge_attr.size(-1),
    }
    model = build_model(model_config.get("type", "gin"), **model_kwargs)

    resolved_device = resolve_device(training_config.get("device", "auto"))
    model = model.to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.get("learning_rate", 1e-3),
        weight_decay=training_config.get("weight_decay", 1e-5),
    )
    criterion = nn.BCEWithLogitsLoss()

    checkpoint_dir = Path(training_config.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = checkpoint_dir / "best.pt"
    latest_checkpoint = checkpoint_dir / "latest.pt"
    best_tanimoto = -1.0

    for epoch in range(1, training_config.get("epochs", 10) + 1):
        train_metrics = _train_one_epoch(model, train_loader, optimizer, criterion, resolved_device)
        valid_metrics = evaluate_model(model, valid_loader, resolved_device)

        print(
            f"epoch={epoch:03d} "
            f"train_bce={train_metrics['bce']:.4f} "
            f"train_bit_acc={train_metrics['bit_accuracy']:.4f} "
            f"train_tanimoto={train_metrics['tanimoto']:.4f} "
            f"valid_bce={valid_metrics['bce']:.4f} "
            f"valid_bit_acc={valid_metrics['bit_accuracy']:.4f} "
            f"valid_tanimoto={valid_metrics['tanimoto']:.4f}"
        )

        state = {
            "epoch": epoch,
            "model_type": model_config.get("type", "gin"),
            "model_kwargs": model_kwargs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "valid_metrics": valid_metrics,
        }
        torch.save(state, latest_checkpoint)
        if valid_metrics["tanimoto"] > best_tanimoto:
            best_tanimoto = valid_metrics["tanimoto"]
            torch.save(state, best_checkpoint)

    return best_checkpoint


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = {"bce": 0.0, "bit_accuracy": 0.0, "tanimoto": 0.0}
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        target = batch.y.float().view_as(logits)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            metrics = compute_fingerprint_metrics(logits, target)
        num_graphs = batch.num_graphs
        total_graphs += num_graphs
        for key in totals:
            totals[key] += metrics[key] * num_graphs

    return {key: value / max(total_graphs, 1) for key, value in totals.items()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a baseline reaction GNN.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--model-type", choices=["gcn", "gin", "gat"], default=None)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    best_checkpoint = train_from_config(
        config_path=args.config,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        model_type=args.model_type,
        device=args.device,
    )
    print(f"best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
