"""
QM9 dataset loading and preprocessing utilities.

Wraps PyTorch Geometric's built-in QM9 dataset for use with the QGNN
pipeline. For Week 2 we work with a small subset (~1000 molecules) and
target the HOMO-LUMO gap (property index 4 in QM9).
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import random_split
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader


# QM9 property indices (0-based).
# NOTE on units: PyTorch Geometric's QM9 loader already converts the energy
# targets from Hartree to eV during processing, so the values returned here for
# homo/lumo/gap/zpve/U0/U/H/G are in eV — not Hartree.
QM9_PROPERTIES = {
    "mu":         0,   # Dipole moment (Debye)
    "alpha":      1,   # Isotropic polarizability (Bohr^3)
    "homo":       2,   # HOMO energy (eV)
    "lumo":       3,   # LUMO energy (eV)
    "gap":        4,   # HOMO-LUMO gap (eV)
    "r2":         5,   # Electronic spatial extent (Bohr^2)
    "zpve":       6,   # Zero-point vibrational energy (eV)
    "U0":         7,   # Internal energy at 0 K (eV)
    "U":          8,   # Internal energy at 298.15 K (eV)
    "H":          9,   # Enthalpy at 298.15 K (eV)
    "G":         10,   # Free energy at 298.15 K (eV)
    "Cv":        11,   # Heat capacity at 298.15 K (cal/mol/K)
}


def load_qm9(
    root: str = "data/raw",
    target: str = "gap",
    subset_size: Optional[int] = 1000,
    batch_size: int = 32,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load QM9 and return train/val/test DataLoaders.

    The dataset is downloaded automatically on first run to ``root``.

    Args:
        root:        Directory where QM9 data will be stored.
        target:      Name of the QM9 property to predict (see QM9_PROPERTIES).
        subset_size: Number of molecules to use (None = full ~130k dataset).
        batch_size:  Mini-batch size.
        val_split:   Fraction of data reserved for validation.
        test_split:  Fraction of data reserved for testing.
        seed:        Random seed for reproducible splits.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if target not in QM9_PROPERTIES:
        raise ValueError(f"Unknown target {target!r}. Choose from: {list(QM9_PROPERTIES)}")

    prop_idx = QM9_PROPERTIES[target]
    Path(root).mkdir(parents=True, exist_ok=True)

    # QM9 stores all 19 targets in data.y — we select one column.
    # Slicing a PyG InMemoryDataset returns a new dataset object (no in-place mutation).
    dataset = QM9(root=root)

    if subset_size is not None:
        dataset = dataset[:subset_size]

    # Build a list of Data objects with the single target column selected.
    # This avoids accidental multi-target training downstream.
    data_list = []
    for data in dataset:
        data.y = data.y[:, prop_idx].unsqueeze(1)  # shape [1, 1]
        data_list.append(data)
    dataset = data_list

    n = len(dataset)
    n_test = max(1, int(n * test_split))
    n_val = max(1, int(n * val_split))
    n_train = n - n_val - n_test

    generator = torch.Generator().manual_seed(seed)
    train_data, val_data, test_data = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
