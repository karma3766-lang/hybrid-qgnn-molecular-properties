"""
Week 2 Interactive Exploration Script
======================================
This script mirrors the content of the week2_exploration.ipynb notebook
as plain Python so it can be run without Jupyter.

Run from the repo root:
    python notebooks/week2_exploration.py

Sections:
  1. Molecular graph construction + visualization
  2. Classical GNN forward pass
  3. Quantum circuit prototype + gradient check
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ===========================================================================
# Section 1: Molecular Graph Construction
# ===========================================================================
print("\n" + "=" * 60)
print("Section 1: Molecular Graph Construction")
print("=" * 60)

from src.data import ATOM_FEATURE_DIM, BOND_FEATURE_DIM, EXAMPLE_SMILES, smiles_to_graph

for name, smiles in EXAMPLE_SMILES.items():
    g = smiles_to_graph(smiles)
    print(f"\n{name.capitalize()}")
    print(f"  SMILES      : {smiles}")
    print(f"  Nodes       : {g.num_nodes}  |  Edges (both dirs): {g.num_edges}")
    print(f"  x           : {tuple(g.x.shape)}  (node features)")
    print(f"  edge_attr   : {tuple(g.edge_attr.shape)}  (edge features)")

print(f"\nAtom feature dim : {ATOM_FEATURE_DIM}")
print(f"Bond feature dim : {BOND_FEATURE_DIM}")

# ===========================================================================
# Section 2: Classical GNN Forward Pass
# ===========================================================================
print("\n" + "=" * 60)
print("Section 2: Classical GNN — Forward Pass")
print("=" * 60)

import torch
from torch_geometric.data import Batch
from src.models import MoleculeGNN

graphs = [smiles_to_graph(s, y=float(i)) for i, s in enumerate(EXAMPLE_SMILES.values())]
batch = Batch.from_data_list(graphs)

model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=64)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parameters: {n_params:,}")

with torch.no_grad():
    predictions = model(batch.x, batch.edge_index, batch.batch)

print(f"Batch size      : {batch.num_graphs}")
print(f"Output shape    : {tuple(predictions.shape)}")
print(f"Predictions     : {predictions.squeeze().numpy().round(3)}")
print("GNN forward pass: OK")

# ===========================================================================
# Section 3: Quantum Circuit + Gradient Check
# ===========================================================================
print("\n" + "=" * 60)
print("Section 3: Quantum Circuit Prototype")
print("=" * 60)

from src.quantum.toy_example import run_toy_demo

result = run_toy_demo(verbose=True)
status = "PASSED" if result["passed"] else "FAILED"
print(f"\nGradient check: {status}")
print("\nWeek 2 exploration complete.")
