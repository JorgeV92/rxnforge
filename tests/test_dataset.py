from __future__ import annotations

from importlib.util import find_spec

import pytest

HAS_GRAPH_DEPS = all(
    find_spec(package) is not None
    for package in ("rdkit", "torch", "torch_geometric")
)
pytestmark = pytest.mark.skipif(not HAS_GRAPH_DEPS, reason="RDKit/PyTorch/PyG are not installed")

import pandas as pd

if HAS_GRAPH_DEPS:
    from torch_geometric.loader import DataLoader  # noqa: E402

    from reaction_gnn.data.dataset import ReactionGraphDataset  # noqa: E402
    from reaction_gnn.models.gnn import GINReactionModel  # noqa: E402


def test_tiny_dataset_processes_to_pyg_data(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "reaction": [
                "CCO>>CC=O",
                "CCN>>CC=N",
            ]
        }
    ).to_csv(raw_dir / "train.csv", index=False)

    dataset = ReactionGraphDataset(
        root=tmp_path,
        split="train",
        limit=2,
        fingerprint_size=128,
        fingerprint_radius=2,
    )

    assert len(dataset) == 2
    assert dataset[0].x.ndim == 2
    assert dataset[0].y.shape == (1, 128)
    assert (tmp_path / "pyg" / "train_2_fp128_r2.pt").exists()


def test_one_forward_pass_through_gin_model(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame({"reaction": ["CCO>>CC=O", "CCN>>CC=N"]}).to_csv(
        raw_dir / "train.csv",
        index=False,
    )
    dataset = ReactionGraphDataset(
        root=tmp_path,
        split="train",
        limit=2,
        fingerprint_size=128,
    )
    batch = next(iter(DataLoader(dataset, batch_size=2)))

    model = GINReactionModel(
        in_channels=batch.num_node_features,
        output_dim=128,
        hidden_dim=16,
        num_layers=1,
        edge_dim=batch.edge_attr.size(-1),
    )
    logits = model(batch)

    assert logits.shape == (2, 128)
