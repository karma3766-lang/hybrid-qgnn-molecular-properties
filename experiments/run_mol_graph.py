"""
Experiment: Molecular graph pipeline demo.

Converts the four example molecules (benzene, ethanol, aspirin, caffeine)
from SMILES to PyTorch Geometric Data objects and prints a summary of
the graph properties (node count, edge count, feature dimensions).

Run from the repo root:
    python experiments/run_mol_graph.py
"""

import sys
from pathlib import Path

# Allow running from repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ATOM_FEATURE_DIM, BOND_FEATURE_DIM, EXAMPLE_SMILES, smiles_to_graph


def main() -> None:
    print("=" * 60)
    print("Molecular Graph Pipeline — Week 2 Demo")
    print("=" * 60)
    print(f"  Atom feature dim : {ATOM_FEATURE_DIM}")
    print(f"  Bond feature dim : {BOND_FEATURE_DIM}")
    print()

    for name, smiles in EXAMPLE_SMILES.items():
        data = smiles_to_graph(smiles)
        print(f"  {name.capitalize():<12}  SMILES: {smiles}")
        print(f"    Nodes         : {data.num_nodes}")
        print(f"    Edges (dirs)  : {data.num_edges}")
        print(f"    x shape       : {tuple(data.x.shape)}")
        print(f"    edge_index    : {tuple(data.edge_index.shape)}")
        print(f"    edge_attr     : {tuple(data.edge_attr.shape)}")
        print()

    print("All molecules parsed successfully.")


if __name__ == "__main__":
    main()
