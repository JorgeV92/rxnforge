"""RDKit to PyTorch Geometric graph featurization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from torch_geometric.data import Data

from reaction_gnn.data.smiles import (
    canonicalize_reaction_side,
    split_molecules,
    split_reaction_smiles,
)

ATOM_FEATURE_SIZE = 8
EDGE_FEATURE_SIZE = 4


class FeaturizationError(ValueError):
    """Raised when a molecule or reaction cannot be featurized."""


@dataclass(frozen=True)
class FingerprintConfig:
    size: int = 2048
    radius: int = 2


def molecule_to_graph(smiles: str, molecule_id: int = 0) -> Data:
    """Convert one molecule SMILES into a PyG ``Data`` object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise FeaturizationError(f"invalid molecule SMILES: {smiles}")
    if mol.GetNumAtoms() == 0:
        raise FeaturizationError(f"molecule has no atoms: {smiles}")

    x = torch.tensor(
        [atom_features(atom, molecule_id) for atom in mol.GetAtoms()],
        dtype=torch.float,
    )
    edge_index, edge_attr = bond_features(mol)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.smiles = smiles
    data.molecule_id = torch.full((mol.GetNumAtoms(),), molecule_id, dtype=torch.long)
    return data


def reaction_smiles_to_data(
    reaction_smiles: str,
    reaction_id: str | None = None,
    fingerprint_config: FingerprintConfig | None = None,
) -> Data:
    """Convert reaction SMILES into a reactant graph with product fingerprint target."""
    reactants, products = split_reaction_smiles(reaction_smiles)
    return reactants_products_to_data(
        reactants_smiles=reactants,
        products_smiles=products,
        reaction_id=reaction_id,
        fingerprint_config=fingerprint_config,
    )


def reactants_products_to_data(
    reactants_smiles: str,
    products_smiles: str,
    reaction_id: str | None = None,
    fingerprint_config: FingerprintConfig | None = None,
) -> Data:
    """Build a disconnected reactant graph and product fingerprint target."""
    fingerprint_config = fingerprint_config or FingerprintConfig()
    reactant_molecules = split_molecules(reactants_smiles)
    if not reactant_molecules:
        raise FeaturizationError("reaction has no reactant molecules")

    x_parts: list[torch.Tensor] = []
    edge_index_parts: list[torch.Tensor] = []
    edge_attr_parts: list[torch.Tensor] = []
    molecule_ids: list[torch.Tensor] = []
    node_offset = 0

    for molecule_id, molecule_smiles in enumerate(reactant_molecules):
        graph = molecule_to_graph(molecule_smiles, molecule_id=molecule_id)
        x_parts.append(graph.x)
        molecule_ids.append(graph.molecule_id)

        if graph.edge_index.numel() > 0:
            edge_index_parts.append(graph.edge_index + node_offset)
            edge_attr_parts.append(graph.edge_attr)
        node_offset += graph.num_nodes

    x = torch.cat(x_parts, dim=0)
    molecule_id_tensor = torch.cat(molecule_ids, dim=0)
    if edge_index_parts:
        edge_index = torch.cat(edge_index_parts, dim=1)
        edge_attr = torch.cat(edge_attr_parts, dim=0)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_FEATURE_SIZE), dtype=torch.float)

    y = product_morgan_fingerprint(products_smiles, config=fingerprint_config).unsqueeze(0)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.molecule_id = molecule_id_tensor
    data.reaction_id = reaction_id or ""
    data.reactants_smiles = reactants_smiles
    data.products_smiles = products_smiles
    data.canonical_reactants = canonicalize_reaction_side(reactants_smiles)
    data.canonical_products = canonicalize_reaction_side(products_smiles)
    data.num_molecules = len(reactant_molecules)
    return data


def product_morgan_fingerprint(
    products_smiles: str,
    config: FingerprintConfig | None = None,
) -> torch.Tensor:
    """Return an OR-combined Morgan fingerprint for product molecules."""
    config = config or FingerprintConfig()
    product_molecules = split_molecules(products_smiles)
    if not product_molecules:
        raise FeaturizationError("reaction has no product molecules")

    combined = np.zeros((config.size,), dtype=np.float32)
    for molecule_smiles in product_molecules:
        mol = Chem.MolFromSmiles(molecule_smiles)
        if mol is None:
            raise FeaturizationError(f"invalid product SMILES: {molecule_smiles}")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, config.radius, nBits=config.size)
        arr = np.zeros((config.size,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        combined = np.maximum(combined, arr.astype(np.float32))

    return torch.from_numpy(combined)


def atom_features(atom: Chem.Atom, molecule_id: int) -> list[float]:
    """Return compact numeric atom features for the MVP baseline."""
    return [
        float(atom.GetAtomicNum()),
        float(atom.GetTotalDegree()),
        float(atom.GetFormalCharge()),
        float(int(atom.GetHybridization())),
        float(atom.GetIsAromatic()),
        float(atom.GetTotalNumHs()),
        float(int(atom.GetChiralTag())),
        float(molecule_id),
    ]


def bond_features(mol: Chem.Mol) -> tuple[torch.Tensor, torch.Tensor]:
    """Return directed edge indices and edge attributes for all bonds."""
    edge_indices: list[list[int]] = []
    edge_attrs: list[list[float]] = []

    for bond in mol.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        features = [
            _bond_type_value(bond),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            float(int(bond.GetStereo())),
        ]

        edge_indices.extend(([source, target], [target, source]))
        edge_attrs.extend((features, features))

    if not edge_indices:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, EDGE_FEATURE_SIZE), dtype=torch.float),
        )

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    return edge_index, edge_attr


def _bond_type_value(bond: Chem.Bond) -> float:
    bond_type = bond.GetBondType()
    if bond_type == Chem.BondType.SINGLE:
        return 1.0
    if bond_type == Chem.BondType.DOUBLE:
        return 2.0
    if bond_type == Chem.BondType.TRIPLE:
        return 3.0
    if bond_type == Chem.BondType.AROMATIC:
        return 1.5
    return 0.0
