"""Build PyTorch Geometric reaction graph datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reaction_gnn.data.dataset import ReactionGraphDataset  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build PyG graph datasets from raw USPTO CSV files."
    )
    parser.add_argument("--root", default="data")
    parser.add_argument("--split", default="all", help="train, valid, test, or all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fingerprint-size", type=int, default=2048)
    parser.add_argument("--fingerprint-radius", type=int, default=2)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    splits = ("train", "valid", "test") if args.split == "all" else (args.split,)
    for split in splits:
        dataset = ReactionGraphDataset(
            root=args.root,
            split=split,
            limit=args.limit,
            fingerprint_size=args.fingerprint_size,
            fingerprint_radius=args.fingerprint_radius,
        )
        print(f"built {split}: {len(dataset)} graphs")


if __name__ == "__main__":
    main()
