"""Download USPTO reaction splits through PyTDC."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def download_uspto(
    output_dir: str | Path = "data/raw",
    limit: int | None = None,
) -> dict[str, Path]:
    """Download USPTO splits with PyTDC and write train/valid/test CSV files."""
    from tdc.generation import Reaction

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data = Reaction(name="USPTO")
    splits = data.get_split()

    written: dict[str, Path] = {}
    for split_name in ("train", "valid", "test"):
        source_key = _resolve_split_key(splits, split_name)
        frame = _prepare_split_frame(splits[source_key], split_name=split_name, limit=limit)
        path = output_path / f"{split_name}.csv"
        frame.to_csv(path, index=False)
        written[split_name] = path

    return written


def _resolve_split_key(splits: dict[str, pd.DataFrame], split_name: str) -> str:
    aliases = {"valid": ("valid", "validation", "val")}
    for key in aliases.get(split_name, (split_name,)):
        if key in splits:
            return key
    available = ", ".join(sorted(splits))
    raise KeyError(f"PyTDC did not return a '{split_name}' split. Available splits: {available}")


def _prepare_split_frame(
    frame: pd.DataFrame,
    split_name: str,
    limit: int | None,
) -> pd.DataFrame:
    prepared = frame.copy()
    if limit is not None:
        prepared = prepared.head(limit)

    if "reaction_id" not in prepared.columns:
        prepared.insert(0, "reaction_id", [f"{split_name}_{idx}" for idx in range(len(prepared))])
    if "split" not in prepared.columns:
        prepared.insert(1, "split", split_name)
    if "source" not in prepared.columns:
        prepared.insert(2, "source", "USPTO")

    return prepared


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download USPTO reaction splits through PyTDC.")
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Directory for raw split CSV files.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional per-split row limit.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    written = download_uspto(output_dir=args.output_dir, limit=args.limit)
    for split_name, path in written.items():
        print(f"wrote {split_name}: {path}")


if __name__ == "__main__":
    main()
