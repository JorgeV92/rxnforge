from __future__ import annotations

from importlib.util import find_spec

import pytest

pytestmark = pytest.mark.skipif(find_spec("rdkit") is None, reason="RDKit is not installed")

if find_spec("rdkit") is not None:
    from reaction_gnn.data.smiles import (  # noqa: E402
        canonicalize_smiles,
        split_molecules,
        split_reaction_smiles,
    )


def test_canonicalize_smiles_returns_canonical_form() -> None:
    assert canonicalize_smiles("C(C)O") == "CCO"


def test_canonicalize_smiles_handles_invalid_input() -> None:
    assert canonicalize_smiles("not-a-smiles") == ""
    assert canonicalize_smiles("") == ""


def test_split_reaction_smiles_supports_agents_field() -> None:
    reactants, products = split_reaction_smiles("CCO>O>[CH3]C=O")
    assert reactants == "CCO"
    assert products == "[CH3]C=O"


def test_split_molecules_filters_empty_parts() -> None:
    assert split_molecules("CCO..O") == ["CCO", "O"]


def test_split_reaction_smiles_rejects_invalid_reaction() -> None:
    with pytest.raises(ValueError):
        split_reaction_smiles("CCO")
