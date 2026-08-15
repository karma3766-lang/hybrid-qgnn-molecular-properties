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


class TargetNormalizer:
    """
    Per-target standardizer for regression labels: ``(y - mean) / std``.

    Fitted on the training split only (to avoid train/val/test leakage). The
    transform is invertible so predictions can be mapped back to the target's
    original units for reporting.

    Args:
        mean: Mean of the training targets.
        std:  Standard deviation of the training targets (guarded to be > 0).
    """

    def __init__(self, mean: float, std: float) -> None:
        self.mean = float(mean)
        # Guard against a degenerate (near-constant) target column.
        self.std = float(std) if float(std) > 1e-12 else 1.0

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        """Standardize targets to zero mean / unit variance."""
        return (y - self.mean) / self.std

    def inverse_transform(self, y: torch.Tensor) -> torch.Tensor:
        """Map standardized values (e.g. model predictions) back to original units."""
        return y * self.std + self.mean


def load_qm9(
    root: str = "data/raw",
    target: str = "gap",
    subset_size: Optional[int] = 1000,
    batch_size: int = 32,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
    normalize: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, TargetNormalizer]:
    """
    Load QM9 and return train/val/test DataLoaders plus a target normalizer.

    The dataset is downloaded automatically on first run to ``root``.

    Args:
        root:        Directory where QM9 data will be stored.
        target:      Name of the QM9 property to predict (see QM9_PROPERTIES).
        subset_size: Number of molecules to use (None = full ~130k dataset).
        batch_size:  Mini-batch size.
        val_split:   Fraction of data reserved for validation.
        test_split:  Fraction of data reserved for testing.
        seed:        Random seed for reproducible splits.
        normalize:   If True, standardize the target using statistics computed
                     from the training split only, and apply the same transform
                     to val/test. If False, targets are left in original units.

    Returns:
        (train_loader, val_loader, test_loader, normalizer)

        ``normalizer`` is a :class:`TargetNormalizer`. When ``normalize`` is True
        the loaders yield standardized targets and ``normalizer`` inverts them
        back to original units for reporting; when False it is an identity
        transform (mean 0, std 1) so callers can invoke it unconditionally.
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

    # Fit the target normalizer on the TRAINING split only, then apply it to
    # every split. Subsets reference the same Data objects in ``dataset``, so
    # transforming ``dataset`` in place updates what all three loaders yield.
    if normalize:
        train_targets = torch.cat([d.y for d in train_data], dim=0)  # [n_train, 1]
        normalizer = TargetNormalizer(train_targets.mean().item(), train_targets.std().item())
        for data in dataset:
            data.y = normalizer.transform(data.y)
    else:
        normalizer = TargetNormalizer(mean=0.0, std=1.0)  # identity

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, normalizer
