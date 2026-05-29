"""Helpers for reading raw USPTO split files with tolerant column detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from reaction_gnn.data.smiles import split_reaction_smiles

REACTION_COLUMN_CANDIDATES = (
    "reaction",
    "Reaction",
    "rxn",
    "rxn_smiles",
    "reaction_smiles",
    "ReactionSmiles",
    "mapped_reaction_smiles",
    "smiles",
)
REACTANTS_COLUMN_CANDIDATES = (
    "reactants",
    "reactant",
    "reactants_smiles",
    "Reactants",
    "reactant_smiles",
)
PRODUCTS_COLUMN_CANDIDATES = (
    "products",
    "product",
    "products_smiles",
    "Products",
    "product_smiles",
)


def read_reaction_split(raw_dir: str | Path, split: str) -> pd.DataFrame:
    """Read a raw split CSV from ``raw_dir``."""
    path = Path(raw_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing raw split: {path}")
    return pd.read_csv(path)


def find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Find the first matching column, using case-insensitive fallback."""
    exact = [column for column in candidates if column in df.columns]
    if exact:
        return exact[0]

    lower_to_original = {str(column).lower(): str(column) for column in df.columns}
    for candidate in candidates:
        match = lower_to_original.get(candidate.lower())
        if match is not None:
            return match
    return None


def detect_reaction_columns(df: pd.DataFrame) -> tuple[str | None, str | None, str | None]:
    """Return detected reaction, reactants, and products columns."""
    reaction_col = find_column(df, REACTION_COLUMN_CANDIDATES)
    reactants_col = find_column(df, REACTANTS_COLUMN_CANDIDATES)
    products_col = find_column(df, PRODUCTS_COLUMN_CANDIDATES)
    return reaction_col, reactants_col, products_col


def extract_reactants_products(row: pd.Series, df: pd.DataFrame) -> tuple[str, str]:
    """Extract reactant and product SMILES from a row."""
    reaction_col, reactants_col, products_col = detect_reaction_columns(df)

    if reactants_col is not None and products_col is not None:
        reactants = _string_value(row[reactants_col])
        products = _string_value(row[products_col])
        if reactants and products:
            return reactants, products

    if reaction_col is not None:
        return split_reaction_smiles(_string_value(row[reaction_col]))

    raise ValueError(
        "could not find reaction column or reactants/products columns in raw split; "
        f"available columns: {list(df.columns)}"
    )


def row_reaction_id(row: pd.Series, split: str, row_number: int) -> str:
    """Return a stable reaction id for metadata."""
    for column in ("reaction_id", "id", "ID", "rxn_id"):
        if column in row and pd.notna(row[column]):
            return str(row[column])
    return f"{split}_{row_number}"


def _string_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()
