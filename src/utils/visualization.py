"""
Molecular graph visualization utilities.

Uses NetworkX and Matplotlib to render molecular graphs produced by
the mol_graph pipeline, providing a quick sanity-check of graph topology.
"""

from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
from rdkit import Chem
from torch_geometric.data import Data


def pyg_to_nx(data: Data) -> nx.Graph:
    """
    Convert a PyTorch Geometric Data object to a NetworkX graph.

    Node attributes stored: 'atomic_num' (from x[:,0]).
    Edge attributes stored: 'bond_type_idx' (from edge_attr[:,0:5] argmax).
    """
    G = nx.Graph()
    num_nodes = data.x.shape[0]
    G.add_nodes_from(range(num_nodes))

    for i in range(num_nodes):
        G.nodes[i]["atomic_num"] = int(data.x[i, 0].item())

    # edge_index is [2, num_edges] with both directions; only add each pair once.
    edge_index = data.edge_index.t().tolist()
    for k, (u, v) in enumerate(edge_index):
        if u < v:  # avoid duplicates
            G.add_edge(u, v)

    return G


_ATOMIC_SYMBOLS = {
    1: "H", 6: "C", 7: "N", 8: "O", 9: "F",
    15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}

_NODE_COLORS = {
    1: "#AAAAAA",   # H — light grey
    6: "#333333",   # C — dark grey
    7: "#3050F8",   # N — blue
    8: "#FF0D0D",   # O — red
    9: "#90E050",   # F — green
    15: "#FF8000",  # P — orange
    16: "#FFFF30",  # S — yellow
    17: "#1FF01F",  # Cl — green
    35: "#A62929",  # Br — brown
    53: "#940094",  # I — purple
}


def draw_mol_graph(
    data: Data,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
) -> nx.Graph:
    """
    Draw a molecular graph with atom labels and element-coloured nodes.

    Args:
        data:  PyTorch Geometric Data object produced by smiles_to_graph().
        title: Optional plot title (e.g. the molecule name).
        ax:    Existing Matplotlib Axes to draw on. Creates a new figure if None.
        show:  Whether to call plt.show() after drawing.

    Returns:
        The NetworkX graph used for layout.
    """
    G = pyg_to_nx(data)

    node_labels = {
        i: _ATOMIC_SYMBOLS.get(G.nodes[i]["atomic_num"], "?")
        for i in G.nodes
    }
    node_colors = [
        _NODE_COLORS.get(G.nodes[i]["atomic_num"], "#CCCCCC") for i in G.nodes
    ]

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600, ax=ax)
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_color="white", font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, width=2, ax=ax)
    ax.set_axis_off()

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")

    if show:
        plt.tight_layout()
        plt.show()

    return G


def draw_example_molecules(show: bool = True) -> None:
    """
    Draw the four example molecules (benzene, ethanol, aspirin, caffeine)
    in a 2×2 grid for a quick topology sanity check.
    """
    from src.data.mol_graph import EXAMPLE_SMILES, smiles_to_graph

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Example Molecular Graphs", fontsize=14, fontweight="bold")

    for ax, (name, smi) in zip(axes.flat, EXAMPLE_SMILES.items()):
        data = smiles_to_graph(smi)
        draw_mol_graph(data, title=f"{name.capitalize()}\n({smi})", ax=ax, show=False)

    plt.tight_layout()
    if show:
        plt.show()
