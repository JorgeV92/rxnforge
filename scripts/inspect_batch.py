"""Inspect one PyG batch from a processed reaction graph dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from torch_geometric.loader import DataLoader  # noqa: E402

from reaction_gnn.data.dataset import ReactionGraphDataset  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect one reaction graph batch.")
    parser.add_argument("--root", default="data")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    dataset = ReactionGraphDataset(root=args.root, split=args.split, limit=args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))
    print(batch)
    print(f"x: {tuple(batch.x.shape)}")
    print(f"edge_index: {tuple(batch.edge_index.shape)}")
    print(f"edge_attr: {tuple(batch.edge_attr.shape)}")
    print(f"y: {tuple(batch.y.shape)}")
    print(f"num_graphs: {batch.num_graphs}")


if __name__ == "__main__":
    main()
