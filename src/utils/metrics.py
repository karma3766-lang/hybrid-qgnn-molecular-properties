"""
Evaluation metrics and training history helpers.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import torch


def mean_absolute_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean absolute error between two tensors."""
    return torch.mean(torch.abs(pred - target)).item()


def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "Training History",
    show: bool = True,
) -> None:
    """
    Plot train/val MAE curves from a history dictionary.

    Args:
        history: dict with 'train_mae' and 'val_mae' lists.
        title:   Plot title.
        show:    Whether to call plt.show().
    """
    epochs = range(1, len(history["train_mae"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_mae"], label="Train MAE")
    plt.plot(epochs, history["val_mae"], label="Val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if show:
        plt.show()
