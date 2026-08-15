"""
Molecular graph construction from SMILES strings.

Converts a SMILES string into a PyTorch Geometric Data object using RDKit
for parsing and feature extraction. This module is the primary data
preprocessing component for the QGNN pipeline.
"""

from typing import List, Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdchem
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Feature encoding helpers
# ---------------------------------------------------------------------------

# Ordered lists used for one-hot encoding. Unknown values map to the last bin.
_HYBRIDIZATION_TYPES: List[rdchem.HybridizationType] = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
    rdchem.HybridizationType.SP3D,
    rdchem.HybridizationType.SP3D2,
]

_BOND_TYPES: List[rdchem.BondType] = [
    rdchem.BondType.SINGLE,
    rdchem.BondType.DOUBLE,
    rdchem.BondType.TRIPLE,
    rdchem.BondType.AROMATIC,
]


def _one_hot(value, choices: list) -> List[int]:
    """Return a one-hot vector of length len(choices)+1 (last bin = 'other')."""
    enc = [0] * (len(choices) + 1)
    try:
        enc[choices.index(value)] = 1
    except ValueError:
        enc[-1] = 1
    return enc


def _atom_features(atom: rdchem.Atom) -> List[float]:
    """
    Extract a fixed-size feature vector for a single atom.

    Features (in order):
      - atomic number (int, kept raw — readily scaled later)
      - degree (number of heavy-atom neighbors)
      - formal charge
      - hybridization one-hot (SP / SP2 / SP3 / SP3D / SP3D2 / other)
      - is aromatic (bool)
      - total number of Hs
    """
    hyb_one_hot = _one_hot(atom.GetHybridization(), _HYBRIDIZATION_TYPES)
    features: List[float] = [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        *hyb_one_hot,                   # 6 values
        int(atom.GetIsAromatic()),
        atom.GetTotalNumHs(),
    ]
    return features


def _bond_features(bond: rdchem.Bond) -> List[float]:
    """
    Extract a fixed-size feature vector for a single bond.

    Features (in order):
      - bond type one-hot (single / double / triple / aromatic / other)
      - is conjugated (bool)
      - is in ring (bool)
    """
    bt_one_hot = _one_hot(bond.GetBondType(), _BOND_TYPES)
    features: List[float] = [
        *bt_one_hot,                    # 5 values
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
    ]
    return features


# Derived constants — useful for downstream model construction.
ATOM_FEATURE_DIM: int = len(_atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_FEATURE_DIM: int = len(_bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


# ---------------------------------------------------------------------------
# Main conversion function
# ---------------------------------------------------------------------------

def smiles_to_graph(smiles: str, y: Optional[float] = None) -> Data:
    """
    Convert a SMILES string to a PyTorch Geometric Data object.

    Args:
        smiles: A valid SMILES string (e.g. "c1ccccc1" for benzene).
        y:      Optional scalar regression target (e.g. HOMO-LUMO gap).

    Returns:
        A PyTorch Geometric Data object with:
          - x         : node feature matrix  [num_atoms, ATOM_FEATURE_DIM]
          - edge_index: COO connectivity      [2, 2 * num_bonds]  (undirected)
          - edge_attr : edge feature matrix  [2 * num_bonds, BOND_FEATURE_DIM]
          - smiles    : original SMILES string
          - y         : optional target tensor [1]

    Raises:
        ValueError: If RDKit cannot parse the SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    # --- Node features ---
    atom_feats = [_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_feats, dtype=torch.float)

    # --- Edge index and edge features (both directions for undirected graph) ---
    src_list, dst_list, edge_feat_list = [], [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feats = _bond_features(bond)
        # Add both directions
        src_list += [i, j]
        dst_list += [j, i]
        edge_feat_list += [feats, feats]

    if len(src_list) == 0:
        # Single-atom molecule — no edges
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_feat_list, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)

    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)

    return data


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def smiles_list_to_graphs(
    smiles_list: List[str],
    targets: Optional[List[float]] = None,
) -> List[Data]:
    """
    Convert a list of SMILES strings to a list of Data objects.

    Molecules that fail to parse are skipped with a warning.
    """
    import warnings

    graphs = []
    for i, smi in enumerate(smiles_list):
        y = targets[i] if targets is not None else None
        try:
            graphs.append(smiles_to_graph(smi, y=y))
        except ValueError as e:
            warnings.warn(str(e))
    return graphs


# ---------------------------------------------------------------------------
# Example molecules (used in tests and demos)
# ---------------------------------------------------------------------------

EXAMPLE_SMILES = {
    "benzene":  "c1ccccc1",
    "ethanol":  "CCO",
    "aspirin":  "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
}
