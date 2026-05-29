from __future__ import annotations

from importlib.util import find_spec

import pytest

HAS_GRAPH_DEPS = all(
    find_spec(package) is not None
    for package in ("rdkit", "torch", "torch_geometric")
)
pytestmark = pytest.mark.skipif(not HAS_GRAPH_DEPS, reason="RDKit/PyTorch/PyG are not installed")

if HAS_GRAPH_DEPS:
    from reaction_gnn.data.featurize import (  # noqa: E402
        ATOM_FEATURE_SIZE,
        EDGE_FEATURE_SIZE,
        FeaturizationError,
        FingerprintConfig,
        molecule_to_graph,
        reactants_products_to_data,
    )


def test_molecule_to_graph_creates_atom_and_bond_features() -> None:
    graph = molecule_to_graph("CCO")

    assert graph.num_nodes == 3
    assert graph.x.shape == (3, ATOM_FEATURE_SIZE)
    assert graph.edge_index.shape == (2, 4)
    assert graph.edge_attr.shape == (4, EDGE_FEATURE_SIZE)
    assert graph.molecule_id.tolist() == [0, 0, 0]


def test_reaction_graph_merges_multiple_reactant_molecules() -> None:
    graph = reactants_products_to_data(
        reactants_smiles="CCO.O",
        products_smiles="CC=O",
        reaction_id="rxn_1",
        fingerprint_config=FingerprintConfig(size=128, radius=2),
    )

    assert graph.num_nodes == 4
    assert graph.y.shape == (1, 128)
    assert graph.reaction_id == "rxn_1"
    assert graph.molecule_id.tolist() == [0, 0, 0, 1]


def test_invalid_molecule_raises_featurization_error() -> None:
    with pytest.raises(FeaturizationError):
        molecule_to_graph("not-a-smiles")
