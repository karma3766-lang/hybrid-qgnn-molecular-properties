"""
Experiment: Classical GNN baseline training on QM9 (small subset).

Trains a 3-layer GCN for HOMO-LUMO gap prediction on the first 1000
molecules of QM9 and reports train/val/test MAE.

Run from the repo root:
    python experiments/run_gnn_baseline.py

Optional flags (edit CONFIG below or pass as env vars):
    SUBSET_SIZE   — number of QM9 molecules to use  (default: 1000)
    EPOCHS        — max training epochs              (default: 50)
    HIDDEN        — GNN hidden channel width         (default: 64)
    BATCH         — mini-batch size                  (default: 32)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data import ATOM_FEATURE_DIM, load_qm9
from src.models import MoleculeGNN, evaluate, train

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG = {
    "data_root":    "data/raw",
    "target":       "gap",          # HOMO-LUMO gap
    "subset_size":  int(os.getenv("SUBSET_SIZE", 1000)),
    "batch_size":   int(os.getenv("BATCH", 32)),
    "hidden":       int(os.getenv("HIDDEN", 64)),
    "epochs":       int(os.getenv("EPOCHS", 50)),
    "lr":           1e-3,
    "dropout":      0.0,
    "patience":     10,
    "seed":         42,
}


def main() -> None:
    print("=" * 60)
    print("Classical GNN Baseline — Week 2")
    print("=" * 60)
    for k, v in CONFIG.items():
        print(f"  {k:<14}: {v}")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}\n")

    # --- Data ---
    print("Loading QM9 subset...")
    train_loader, val_loader, test_loader, normalizer = load_qm9(
        root=CONFIG["data_root"],
        target=CONFIG["target"],
        subset_size=CONFIG["subset_size"],
        batch_size=CONFIG["batch_size"],
        seed=CONFIG["seed"],
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches  : {len(val_loader)}")
    print(f"  Test batches : {len(test_loader)}\n")

    # --- Model ---
    # QM9 provides its own node features (x has 11 dims by default in PyG).
    # We inspect the first batch to get the true in_channels.
    sample_batch = next(iter(train_loader))
    in_channels = sample_batch.x.shape[1]
    print(f"  QM9 node feature dim: {in_channels}")

    model = MoleculeGNN(
        in_channels=in_channels,
        hidden_channels=CONFIG["hidden"],
        out_channels=1,
        dropout=CONFIG["dropout"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")

    # --- Training ---
    print("Training...")
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=CONFIG["epochs"],
        lr=CONFIG["lr"],
        device=device,
        patience=CONFIG["patience"],
        verbose=True,
        normalizer=normalizer,
    )

    # --- Final evaluation (MAE reported in original units via the normalizer) ---
    test_mae = evaluate(model, test_loader, device, normalizer)
    best_val_mae = min(history["val_mae"])
    print()
    print("=" * 60)
    print(f"  Best Val MAE : {best_val_mae:.4f} eV")
    print(f"  Test MAE     : {test_mae:.4f} eV")
    print("=" * 60)
    print("\nBaseline run complete.")


if __name__ == "__main__":
    main()
