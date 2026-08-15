"""
Tests for the molecular graph construction pipeline (src/data/mol_graph.py).
"""

import pytest
import torch

from src.data.mol_graph import (
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    EXAMPLE_SMILES,
    smiles_list_to_graphs,
    smiles_to_graph,
)


class TestSMILESParsing:
    def test_benzene_parses(self):
        data = smiles_to_graph("c1ccccc1")
        assert data is not None

    def test_invalid_smiles_raises(self):
        with pytest.raises(ValueError, match="RDKit could not parse"):
            smiles_to_graph("not_a_smiles_!!!")

    def test_single_atom(self):
        """Methane — single carbon, no bonds."""
        data = smiles_to_graph("C")
        assert data.num_nodes == 1
        assert data.num_edges == 0


class TestGraphStructure:
    @pytest.fixture(params=list(EXAMPLE_SMILES.items()), ids=list(EXAMPLE_SMILES.keys()))
    def graph_and_name(self, request):
        name, smi = request.param
        return name, smiles_to_graph(smi)

    def test_node_feature_shape(self, graph_and_name):
        name, data = graph_and_name
        assert data.x.ndim == 2, f"{name}: x should be 2D"
        assert data.x.shape[1] == ATOM_FEATURE_DIM, (
            f"{name}: expected {ATOM_FEATURE_DIM} features, got {data.x.shape[1]}"
        )

    def test_edge_feature_shape(self, graph_and_name):
        name, data = graph_and_name
        if data.num_edges > 0:
            assert data.edge_attr.ndim == 2
            assert data.edge_attr.shape[1] == BOND_FEATURE_DIM

    def test_edge_index_shape(self, graph_and_name):
        name, data = graph_and_name
        if data.num_edges > 0:
            assert data.edge_index.shape[0] == 2

    def test_undirected_edges(self, graph_and_name):
        """Each bond should appear in both directions."""
        name, data = graph_and_name
        assert data.num_edges % 2 == 0, f"{name}: odd edge count implies missing reverse direction"

    def test_dtypes(self, graph_and_name):
        name, data = graph_and_name
        assert data.x.dtype == torch.float
        assert data.edge_index.dtype == torch.long
        if data.num_edges > 0:
            assert data.edge_attr.dtype == torch.float

    def test_node_count(self):
        """Benzene has 6 carbon atoms (hydrogens are implicit in RDKit default)."""
        data = smiles_to_graph("c1ccccc1")
        assert data.num_nodes == 6

    def test_aspirin_node_count(self):
        """Aspirin: C9H8O4 → 13 heavy atoms."""
        data = smiles_to_graph("CC(=O)Oc1ccccc1C(=O)O")
        assert data.num_nodes == 13

    def test_target_field(self):
        data = smiles_to_graph("CCO", y=1.5)
        assert data.y is not None
        assert data.y.shape == (1,)
        assert abs(data.y.item() - 1.5) < 1e-6


class TestBatchConversion:
    def test_list_conversion(self):
        smiles = list(EXAMPLE_SMILES.values())
        graphs = smiles_list_to_graphs(smiles)
        assert len(graphs) == len(smiles)

    def test_invalid_smiles_skipped(self):
        smiles = ["CCO", "INVALID!!!", "c1ccccc1"]
        graphs = smiles_list_to_graphs(smiles)
        assert len(graphs) == 2  # invalid one is skipped

    def test_with_targets(self):
        smiles = list(EXAMPLE_SMILES.values())
        targets = [float(i) for i in range(len(smiles))]
        graphs = smiles_list_to_graphs(smiles, targets=targets)
        for i, g in enumerate(graphs):
            assert abs(g.y.item() - i) < 1e-6


class TestFeatureDimensions:
    def test_atom_feature_dim_is_positive(self):
        assert ATOM_FEATURE_DIM > 0

    def test_bond_feature_dim_is_positive(self):
        assert BOND_FEATURE_DIM > 0

    def test_atom_feature_dim_value(self):
        # atomic_num(1) + degree(1) + formal_charge(1) + hybridization_onehot(6)
        # + is_aromatic(1) + num_hs(1) = 11
        assert ATOM_FEATURE_DIM == 11

    def test_bond_feature_dim_value(self):
        # bond_type_onehot(5) + is_conjugated(1) + in_ring(1) = 7
        assert BOND_FEATURE_DIM == 7
