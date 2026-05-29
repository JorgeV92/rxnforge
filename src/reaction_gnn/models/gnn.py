"""Baseline graph neural networks for product fingerprint prediction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, GCNConv, GINEConv

from reaction_gnn.models.readout import pool_graph_embeddings


class PredictionHead(nn.Module):
    """Small MLP head that maps graph embeddings to fingerprint logits."""

    def __init__(self, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GCNReactionModel(nn.Module):
    """GCN baseline over reactant molecular graphs."""

    def __init__(
        self,
        in_channels: int,
        output_dim: int = 2048,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        readout: str = "mean",
        edge_dim: int | None = None,
    ) -> None:
        super().__init__()
        del edge_dim
        self.dropout = dropout
        self.readout = readout
        self.node_encoder = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.head = PredictionHead(hidden_dim, output_dim, dropout)

    def forward(self, data: Data | Batch) -> torch.Tensor:
        x, edge_index, _, batch = _unpack_batch(data)
        x = F.relu(self.node_encoder(x))
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = pool_graph_embeddings(x, batch, self.readout)
        return self.head(pooled)


class GINReactionModel(nn.Module):
    """GINE baseline that uses bond edge attributes."""

    def __init__(
        self,
        in_channels: int,
        output_dim: int = 2048,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        readout: str = "mean",
        edge_dim: int = 4,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.readout = readout
        self.node_encoder = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList(
            [
                GINEConv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    ),
                    edge_dim=edge_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = PredictionHead(hidden_dim, output_dim, dropout)

    def forward(self, data: Data | Batch) -> torch.Tensor:
        x, edge_index, edge_attr, batch = _unpack_batch(data)
        x = F.relu(self.node_encoder(x))
        for conv in self.convs:
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = pool_graph_embeddings(x, batch, self.readout)
        return self.head(pooled)


class GATReactionModel(nn.Module):
    """GATv2 baseline with bond edge attributes."""

    def __init__(
        self,
        in_channels: int,
        output_dim: int = 2048,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        readout: str = "mean",
        edge_dim: int = 4,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.readout = readout
        self.node_encoder = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dim,
                    hidden_dim,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    edge_dim=edge_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = PredictionHead(hidden_dim, output_dim, dropout)

    def forward(self, data: Data | Batch) -> torch.Tensor:
        x, edge_index, edge_attr, batch = _unpack_batch(data)
        x = F.relu(self.node_encoder(x))
        for conv in self.convs:
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = pool_graph_embeddings(x, batch, self.readout)
        return self.head(pooled)


def build_model(model_type: str, **kwargs) -> nn.Module:
    """Construct a baseline reaction model by name."""
    normalized = model_type.lower()
    if normalized == "gcn":
        return GCNReactionModel(**kwargs)
    if normalized == "gin":
        return GINReactionModel(**kwargs)
    if normalized == "gat":
        return GATReactionModel(**kwargs)
    raise ValueError(
        f"unknown model type '{model_type}'. Expected gcn, gin, or gat."
    )


def _unpack_batch(
    data: Data | Batch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = data.x
    edge_index = data.edge_index
    edge_attr = data.edge_attr
    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    return x, edge_index, edge_attr, batch
