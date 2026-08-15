"""
End-to-end smoke test on a tiny QM9 subset.

Exercises the real data path — QM9 loading -> GCN forward/backward -> evaluation —
on a handful of molecules, so a reader can confirm the training pipeline works.

Note on runtime:
    PyTorch Geometric processes the *entire* QM9 SDF the first time QM9() is
    constructed (a few minutes, ~230 MB download). To keep the test suite fast and
    offline-friendly, this test SKIPS when QM9 has not been downloaded yet. The
    zero-dependency, sub-minute end-to-end check is ``tests/test_smoke.py`` (it uses
    RDKit-built example molecules and needs no dataset). Once QM9 is present, this
    test runs in a few seconds.

Run:
    python experiments/run_gnn_baseline.py   # downloads QM9 once, then:
    pytest tests/test_qm9_smoke.py -v
"""

from pathlib import Path

import pytest
import torch

from src.data import load_qm9
from src.models import MoleculeGNN, evaluate, train_epoch

# QM9's processed cache lives under <root>/processed/. Skip if it isn't there yet.
_QM9_ROOT = "data/raw"
_QM9_READY = (Path(_QM9_ROOT) / "processed").exists()

pytestmark = pytest.mark.skipif(
    not _QM9_READY,
    reason="QM9 not downloaded yet; run experiments/run_gnn_baseline.py once first. "
           "See tests/test_smoke.py for the no-download end-to-end check.",
)


def test_qm9_subset_end_to_end():
    """Load a tiny QM9 subset and run one train step + evaluation without error."""
    device = torch.device("cpu")  # tiny subset — CPU is fastest and most portable

    # 32 molecules is enough to form a couple of batches for train/val/test.
    train_loader, val_loader, _, normalizer = load_qm9(
        root=_QM9_ROOT,
        target="gap",
        subset_size=32,
        batch_size=8,
        seed=0,
    )

    in_channels = next(iter(train_loader)).x.shape[1]
    model = MoleculeGNN(in_channels=in_channels, hidden_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # One training epoch, then one evaluation pass. Both must return finite MAEs
    # (reported in original target units via the normalizer).
    train_mae = train_epoch(model, train_loader, optimizer, device, normalizer)
    val_mae = evaluate(model, val_loader, device, normalizer)

    assert train_mae == train_mae and train_mae >= 0, "train MAE is NaN/negative"
    assert val_mae == val_mae and val_mae >= 0, "val MAE is NaN/negative"
