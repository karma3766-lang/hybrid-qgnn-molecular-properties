"""
Classical GNN baseline for molecular property prediction.

Implements a 3-layer Graph Convolutional Network (GCN) with global mean
pooling and a two-layer MLP readout head. This serves as the performance
floor against which the hybrid quantum model will later be benchmarked.

Architecture:
    Input node features
        → GCNConv (3 layers, with ReLU activations)
        → Global mean pooling (graph-level embedding)
        → MLP head (2 linear layers → scalar output)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool


class MoleculeGNN(nn.Module):
    """
    3-layer GCN for graph-level molecular property regression.

    Args:
        in_channels:   Dimension of input node features.
        hidden_channels: Width of hidden GCN layers and MLP.
        out_channels:  Number of output values (1 for single-property regression).
        dropout:       Dropout probability applied before the MLP head.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        # Three GCN message-passing layers
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)

        # Two-layer MLP readout
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, out_channels),
        )

        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:          Node feature matrix [num_nodes, in_channels].
            edge_index: Graph connectivity in COO format [2, num_edges].
            batch:      Batch vector mapping each node to its graph index [num_nodes].

        Returns:
            Predicted property values [num_graphs, out_channels].
        """
        # Message passing
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))

        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Graph-level pooling
        x = global_mean_pool(x, batch)  # [num_graphs, hidden_channels]

        # Readout
        return self.mlp(x)              # [num_graphs, out_channels]
