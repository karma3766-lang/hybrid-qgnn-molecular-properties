"""
End-to-end smoke test for the Week 2 stack.

This single test exercises all three Week 2 components in sequence
without requiring network access (no QM9 download):

  1. Molecular graph construction from SMILES
  2. GNN forward pass + gradient step
  3. Quantum circuit forward pass + gradient check

Run:
    pytest tests/test_smoke.py -v
"""

import torch
from torch_geometric.data import Batch

from src.data.mol_graph import ATOM_FEATURE_DIM, EXAMPLE_SMILES, smiles_to_graph
from src.models.gnn import MoleculeGNN
from src.quantum.circuit import N_QUBITS, QuantumCircuit


def test_week2_smoke():
    """Full Week 2 smoke test — all components must run without errors."""

    # ------------------------------------------------------------------ #
    # 1. Molecular graph pipeline
    # ------------------------------------------------------------------ #
    graphs = []
    for name, smi in EXAMPLE_SMILES.items():
        data = smiles_to_graph(smi, y=0.5)
        assert data.num_nodes > 0, f"{name}: no nodes"
        assert data.x.shape[1] == ATOM_FEATURE_DIM
        graphs.append(data)

    # ------------------------------------------------------------------ #
    # 2. Classical GNN forward pass + one training step
    # ------------------------------------------------------------------ #
    batch = Batch.from_data_list(graphs)
    model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=32)
    optimizer_gnn = torch.optim.Adam(model.parameters(), lr=1e-3)

    pred = model(batch.x, batch.edge_index, batch.batch)
    assert pred.shape == (len(graphs), 1), "GNN output shape mismatch"
    assert not torch.isnan(pred).any(), "NaN in GNN output"

    target = torch.full((len(graphs), 1), 0.5)
    loss = torch.nn.functional.l1_loss(pred, target)
    optimizer_gnn.zero_grad()
    loss.backward()
    optimizer_gnn.step()

    # ------------------------------------------------------------------ #
    # 3. Quantum circuit forward pass + gradient check
    # ------------------------------------------------------------------ #
    circuit = QuantumCircuit()
    features = torch.rand(N_QUBITS)
    expvals = circuit(features)

    assert expvals.shape == (N_QUBITS,), "Quantum output shape mismatch"
    assert ((expvals >= -1.0 - 1e-5) & (expvals <= 1.0 + 1e-5)).all(), "Expvals out of range"

    q_loss = expvals.mean()
    q_loss.backward()

    assert circuit.weights.grad is not None, "No gradients from quantum circuit"
    assert circuit.weights.grad.norm().item() > 0, "Zero gradient from quantum circuit"

    print("\nWeek 2 smoke test PASSED.")
