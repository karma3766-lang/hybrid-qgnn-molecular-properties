"""
Tests for the classical GNN baseline (src/models/gnn.py).
"""

import pytest
import torch
from torch_geometric.data import Batch, Data

from src.data.mol_graph import ATOM_FEATURE_DIM, EXAMPLE_SMILES, smiles_to_graph
from src.models.gnn import MoleculeGNN


def _make_batch(smiles_list: list) -> Batch:
    """Helper: convert a list of SMILES to a PyG Batch."""
    graphs = [smiles_to_graph(smi) for smi in smiles_list]
    return Batch.from_data_list(graphs)


class TestMoleculeGNNConstruction:
    def test_default_construction(self):
        model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM)
        assert isinstance(model, MoleculeGNN)

    def test_parameter_count_positive(self):
        model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=32)
        n = sum(p.numel() for p in model.parameters())
        assert n > 0


class TestForwardPass:
    @pytest.fixture
    def model(self):
        return MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=32)

    def test_single_molecule(self, model):
        data = smiles_to_graph("CCO")
        batch_vec = torch.zeros(data.num_nodes, dtype=torch.long)
        out = model(data.x, data.edge_index, batch_vec)
        assert out.shape == (1, 1)

    def test_batched_molecules(self, model):
        smiles = list(EXAMPLE_SMILES.values())
        batch = _make_batch(smiles)
        out = model(batch.x, batch.edge_index, batch.batch)
        assert out.shape == (len(smiles), 1)

    def test_output_is_float(self, model):
        data = smiles_to_graph("c1ccccc1")
        batch_vec = torch.zeros(data.num_nodes, dtype=torch.long)
        out = model(data.x, data.edge_index, batch_vec)
        assert out.dtype == torch.float

    def test_no_nan_in_output(self, model):
        smiles = list(EXAMPLE_SMILES.values())
        batch = _make_batch(smiles)
        out = model(batch.x, batch.edge_index, batch.batch)
        assert not torch.isnan(out).any()


class TestTrainingStep:
    def test_gradient_flows(self):
        """A single backward pass must produce non-zero gradients."""
        model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=32)
        data = smiles_to_graph("CCO", y=1.5)
        batch_vec = torch.zeros(data.num_nodes, dtype=torch.long)

        pred = model(data.x, data.edge_index, batch_vec)
        loss = torch.nn.functional.l1_loss(pred, data.y.unsqueeze(0))
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_loss_decreases(self):
        """Loss should decrease over a few gradient steps (sanity check)."""
        model = MoleculeGNN(in_channels=ATOM_FEATURE_DIM, hidden_channels=32)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        smiles = list(EXAMPLE_SMILES.values())
        targets = [0.1, 0.2, 0.3, 0.4]
        graphs = [smiles_to_graph(s, y=t) for s, t in zip(smiles, targets)]
        batch = Batch.from_data_list(graphs)
        y = torch.tensor(targets).unsqueeze(1)

        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.batch)
            loss = torch.nn.functional.l1_loss(pred, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "Loss did not decrease over 5 steps"
