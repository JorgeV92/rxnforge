"""PyTorch Geometric datasets for reaction graph experiments."""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import InMemoryDataset
from tqdm import tqdm

from reaction_gnn.data.featurize import (
    FeaturizationError,
    FingerprintConfig,
    reactants_products_to_data,
)
from reaction_gnn.data.splits import (
    extract_reactants_products,
    read_reaction_split,
    row_reaction_id,
)


class ReactionGraphDataset(InMemoryDataset):
    """In-memory USPTO reaction graph dataset for the MVP baseline."""

    def __init__(
        self,
        root: str | Path = "data",
        split: str = "train",
        limit: int | None = None,
        fingerprint_size: int = 2048,
        fingerprint_radius: int = 2,
        transform=None,
        pre_transform=None,
    ) -> None:
        self.split = split
        self.limit = limit
        self.fingerprint_config = FingerprintConfig(
            size=fingerprint_size,
            radius=fingerprint_radius,
        )
        super().__init__(str(root), transform=transform, pre_transform=pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_dir(self) -> str:
        return str(Path(self.root) / "raw")

    @property
    def processed_dir(self) -> str:
        return str(Path(self.root) / "pyg")

    @property
    def raw_file_names(self) -> list[str]:
        return [f"{self.split}.csv"]

    @property
    def processed_file_names(self) -> list[str]:
        limit_label = self.limit if self.limit is not None else "all"
        fp = self.fingerprint_config
        return [f"{self.split}_{limit_label}_fp{fp.size}_r{fp.radius}.pt"]

    def download(self) -> None:
        missing = Path(self.raw_paths[0])
        raise FileNotFoundError(
            f"Missing raw split {missing}. Run `reaction-gnn download` or "
            "`python scripts/download_data.py` first."
        )

    def process(self) -> None:
        df = read_reaction_split(self.raw_dir, self.split)
        if self.limit is not None:
            df = df.head(self.limit)

        data_list = []
        skipped = 0
        for row_number, (_, row) in enumerate(
            tqdm(df.iterrows(), total=len(df), desc=f"featurizing {self.split}")
        ):
            try:
                reactants, products = extract_reactants_products(row, df)
                data = reactants_products_to_data(
                    reactants_smiles=reactants,
                    products_smiles=products,
                    reaction_id=row_reaction_id(row, self.split, row_number),
                    fingerprint_config=self.fingerprint_config,
                )
            except (FeaturizationError, ValueError):
                skipped += 1
                continue

            if self.pre_transform is not None:
                data = self.pre_transform(data)
            data_list.append(data)

        if not data_list:
            raise RuntimeError(
                f"no valid reaction graphs were built from split '{self.split}'. "
                f"Skipped {skipped} rows."
            )

        Path(self.processed_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.collate(data_list), self.processed_paths[0])


def build_reaction_graph_dataset(
    root: str | Path = "data",
    split: str = "train",
    limit: int | None = None,
    fingerprint_size: int = 2048,
    fingerprint_radius: int = 2,
) -> ReactionGraphDataset:
    """Construct and process a ``ReactionGraphDataset`` if needed."""
    return ReactionGraphDataset(
        root=root,
        split=split,
        limit=limit,
        fingerprint_size=fingerprint_size,
        fingerprint_radius=fingerprint_radius,
    )
