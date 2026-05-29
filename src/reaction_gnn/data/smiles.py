"""Utilities for working with molecule and reaction SMILES strings."""

from __future__ import annotations

from rdkit import Chem


def canonicalize_smiles(smiles: str) -> str:
    """Return canonical SMILES, or an empty string when RDKit cannot parse it."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ""

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ""

    return Chem.MolToSmiles(mol, canonical=True)


def split_reaction_smiles(reaction: str) -> tuple[str, str]:
    """Split reaction SMILES into reactants and products.

    Supports both ``reactants>>products`` and ``reactants>agents>products``.
    Agent/reagent strings are intentionally ignored for the MVP.
    """
    if not isinstance(reaction, str) or not reaction.strip():
        raise ValueError("reaction SMILES must be a non-empty string")

    parts = reaction.strip().split(">")
    if len(parts) != 3:
        raise ValueError(
            "reaction SMILES must use 'reactants>>products' or 'reactants>agents>products'"
        )

    reactants, _, products = parts
    if not reactants.strip() or not products.strip():
        raise ValueError("reaction SMILES must include reactants and products")

    return reactants.strip(), products.strip()


def split_molecules(smiles: str) -> list[str]:
    """Split a dot-separated molecule side into individual molecule SMILES."""
    if not isinstance(smiles, str) or not smiles.strip():
        return []
    return [part.strip() for part in smiles.split(".") if part.strip()]


def canonicalize_reaction_side(smiles: str) -> str:
    """Canonicalize each molecule in a reaction side and join valid molecules."""
    canonical = [canonicalize_smiles(part) for part in split_molecules(smiles)]
    return ".".join(part for part in canonical if part)


def is_valid_smiles(smiles: str) -> bool:
    """Return whether RDKit can parse a molecule SMILES string."""
    return bool(canonicalize_smiles(smiles))
