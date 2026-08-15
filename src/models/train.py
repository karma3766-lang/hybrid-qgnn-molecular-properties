"""
Training and evaluation loop for the classical GNN baseline.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from .gnn import MoleculeGNN


def _reported_mae(pred: torch.Tensor, target: torch.Tensor, normalizer=None) -> float:
    """
    Mean absolute error for reporting.

    If a ``normalizer`` is given, both prediction and target are mapped back to
    the original target units before the MAE is computed, so the reported number
    is interpretable (e.g. eV) rather than in standardized space.
    """
    if normalizer is not None:
        pred = normalizer.inverse_transform(pred)
        target = normalizer.inverse_transform(target)
    return nn.functional.l1_loss(pred, target).item()


def train_epoch(
    model: MoleculeGNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    normalizer=None,
) -> float:
    """
    Run one training epoch. Returns mean MAE over the epoch.

    The optimization loss is computed on the (standardized) targets the loader
    yields; the returned MAE is de-standardized via ``normalizer`` when provided,
    so it is reported in the target's original units.
    """
    model.train()
    total_mae = 0.0
    total_samples = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch.x, batch.edge_index, batch.batch)
        loss = nn.functional.l1_loss(pred, batch.y)
        loss.backward()
        optimizer.step()
        total_mae += _reported_mae(pred.detach(), batch.y, normalizer) * batch.num_graphs
        total_samples += batch.num_graphs

    return total_mae / total_samples


@torch.no_grad()
def evaluate(
    model: MoleculeGNN,
    loader: DataLoader,
    device: torch.device,
    normalizer=None,
) -> float:
    """
    Evaluate the model and return mean MAE.

    When ``normalizer`` is provided, the MAE is reported in the target's original
    units (predictions and targets are inverse-transformed first).
    """
    model.eval()
    total_mae = 0.0
    total_samples = 0

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch.x, batch.edge_index, batch.batch)
        total_mae += _reported_mae(pred, batch.y, normalizer) * batch.num_graphs
        total_samples += batch.num_graphs

    return total_mae / total_samples


def train(
    model: MoleculeGNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    patience: int = 10,
    verbose: bool = True,
    normalizer=None,
) -> Dict[str, list]:
    """
    Full training loop with early stopping.

    Args:
        model:         The GNN model to train.
        train_loader:  DataLoader for training data.
        val_loader:    DataLoader for validation data.
        epochs:        Maximum number of epochs.
        lr:            Initial learning rate for Adam.
        device:        Torch device. Defaults to CUDA if available, else CPU.
        patience:      Early stopping patience (epochs without val improvement).
        verbose:       Whether to print per-epoch metrics.
        normalizer:    Optional TargetNormalizer; when given, reported train/val
                       MAE are de-standardized to the target's original units.

    Returns:
        Dictionary with 'train_mae' and 'val_mae' lists (one entry per epoch),
        reported in original target units when ``normalizer`` is provided.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=patience // 2)

    history: Dict[str, list] = {"train_mae": [], "val_mae": []}
    best_val_mae = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        train_mae = train_epoch(model, train_loader, optimizer, device, normalizer)
        val_mae = evaluate(model, val_loader, device, normalizer)
        scheduler.step(val_mae)

        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        if verbose:
            print(f"Epoch {epoch:03d} | Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (no val improvement for {patience} epochs).")
                break

    return history
