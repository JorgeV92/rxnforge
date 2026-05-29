"""Load downloaded USPTO split metadata into PostgreSQL."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from sqlalchemy import select

from reaction_gnn.data.smiles import (
    canonicalize_reaction_side,
    canonicalize_smiles,
    split_molecules,
)
from reaction_gnn.data.splits import extract_reactants_products, read_reaction_split
from reaction_gnn.db.models import MoleculeRecord, ReactionRecord
from reaction_gnn.db.session import session_scope


def load_split_to_postgres(
    split: str = "train",
    raw_dir: str | Path = "data/raw",
    limit: int | None = None,
    database_url: str | None = None,
    source: str = "USPTO",
) -> int:
    """Load a raw CSV split into PostgreSQL and return inserted reaction count."""
    df = read_reaction_split(raw_dir, split)
    if limit is not None:
        df = df.head(limit)

    inserted = 0
    with session_scope(database_url=database_url) as session:
        for _, row in df.iterrows():
            reactants, products, is_valid = _extract_or_invalid(row, df)
            canonical_reactants = canonicalize_reaction_side(reactants)
            canonical_products = canonicalize_reaction_side(products)
            is_valid = is_valid and bool(canonical_reactants) and bool(canonical_products)

            session.add(
                ReactionRecord(
                    source=source,
                    split=split,
                    reactants_smiles=reactants,
                    products_smiles=products,
                    canonical_reactants=canonical_reactants,
                    canonical_products=canonical_products,
                    is_valid=is_valid,
                )
            )
            for molecule_smiles in split_molecules(reactants) + split_molecules(products):
                _add_molecule_if_missing(session, molecule_smiles)

            inserted += 1
            if inserted % 1000 == 0:
                session.commit()

    return inserted


def _extract_or_invalid(row: pd.Series, df: pd.DataFrame) -> tuple[str, str, bool]:
    try:
        reactants, products = extract_reactants_products(row, df)
    except ValueError:
        return "", "", False
    return reactants, products, True


def _add_molecule_if_missing(session, smiles: str) -> None:
    canonical = canonicalize_smiles(smiles)
    if not canonical:
        return

    existing = session.execute(
        select(MoleculeRecord).where(MoleculeRecord.canonical_smiles == canonical)
    ).scalar_one_or_none()
    if existing is not None:
        return

    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return

    session.add(
        MoleculeRecord(
            smiles=smiles,
            canonical_smiles=canonical,
            num_atoms=mol.GetNumAtoms(),
            num_bonds=mol.GetNumBonds(),
        )
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load raw USPTO metadata into PostgreSQL.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--source", default="USPTO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    inserted = load_split_to_postgres(
        split=args.split,
        raw_dir=args.raw_dir,
        limit=args.limit,
        database_url=args.database_url,
        source=args.source,
    )
    print(f"loaded {inserted} reactions")


if __name__ == "__main__":
    main()
