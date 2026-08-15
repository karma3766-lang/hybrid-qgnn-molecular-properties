# Hybrid Quantum Graph Neural Network for Molecular Property Prediction

A research prototype exploring whether a parameterized quantum circuit can serve as a
node-feature encoder inside a graph neural network for predicting molecular properties
from the QM9 dataset.

> **Status: early work in progress.** The classical pipeline (SMILES → graph → GNN) and
> a standalone quantum circuit both work; the *integration* of the two — the actual
> "hybrid" model — is the next step and is **not implemented yet**. There are **no
> trained results or benchmarks** in this repository. See
> [Current Status](#current-status).

---

## Motivation

Predicting quantum-mechanical properties of molecules (energies, HOMO–LUMO gaps,
dipole moments) is a core task in computational chemistry and drug discovery. Graph
neural networks are a natural fit because molecules *are* graphs — atoms as nodes,
bonds as edges.

The open question this project probes is narrow and specific: **can a variational
quantum circuit, used to encode per-atom feature vectors, add anything a classical
encoder of equal size cannot?** Parameterized quantum circuits can represent certain
correlated feature maps compactly, and molecular systems are themselves quantum, which
makes the pairing worth testing empirically. This repository is the scaffolding for
that experiment — a working classical baseline and a working quantum circuit, built so
the two can be joined and compared honestly. It does not claim any advantage; the point
is to *measure* whether one exists.

---

## Architecture

The intended data flow is SMILES → molecular graph → GNN message passing → (quantum
node encoding) → property prediction. The solid path below is implemented today; the
dashed path — feeding atom features through the quantum circuit before message passing —
is the **planned** integration step.

```mermaid
flowchart LR
    A["SMILES string<br/>e.g. c1ccccc1"] --> B["RDKit parse<br/>+ featurize"]
    B --> C["PyG graph<br/>x, edge_index, edge_attr"]
    C --> D["GCN layers<br/>3× GCNConv + ReLU"]
    D --> E["Global mean pool<br/>graph embedding"]
    E --> F["MLP head"]
    F --> G["Predicted property<br/>e.g. HOMO–LUMO gap"]

    C -.->|planned| Q["Quantum node encoder<br/>4-qubit VQC (PennyLane)"]
    Q -.->|planned| D

    classDef planned stroke-dasharray: 5 5,fill:#f5f5f5,stroke:#999,color:#333;
    class Q planned;
```

**Components**

| Layer | What it does | Module |
|---|---|---|
| Molecular graph | RDKit parses SMILES; atoms → 11-dim node features, bonds → 7-dim edge features | `src/data/mol_graph.py` |
| Dataset | Loads QM9 (subset), selects one target, splits train/val/test | `src/data/dataset.py` |
| Classical GNN | 3-layer GCN + global mean pool + 2-layer MLP readout | `src/models/gnn.py` |
| Training | Adam + `ReduceLROnPlateau` + early stopping, MAE loss | `src/models/train.py` |
| Quantum circuit | 4-qubit angle-encoding VQC, PauliZ readout, autograd-compatible (**standalone**) | `src/quantum/circuit.py` |

---

## Repository layout

```
src/
  data/       mol_graph.py (SMILES→graph), dataset.py (QM9 loader)
  models/     gnn.py (GCN baseline), train.py (train/eval loop)
  quantum/    circuit.py (VQC), toy_example.py (gradient-flow demo)
  utils/      metrics.py, visualization.py
tests/        unit tests + smoke tests
experiments/  runnable demo scripts
configs/      YAML configs for the baseline and the circuit
notebooks/    exploration scripts
```

---

## Install (from scratch)

Requires Python 3.10.

**Option A — conda (recommended):**

```bash
conda env create -f environment.yml
conda activate qgnn
```

**Option B — pip in a virtualenv:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Modern PyTorch Geometric (2.8) installs cleanly with pip for the layers used here — no
separate `torch-scatter`/`torch-sparse` wheels are needed.

> **macOS note:** if you hit `OMP: Error #15` (duplicate OpenMP runtime), set
> `export KMP_DUPLICATE_LIB_OK=TRUE` before running.

---

## Run

All commands are run from the repository root.

```bash
# 1. Fast end-to-end sanity check — no dataset download, runs in seconds
pytest tests/test_smoke.py -v

# 2. Molecular graph pipeline demo (builds graphs for a few example molecules)
python experiments/run_mol_graph.py

# 3. Quantum circuit demo (confirms gradients flow through the VQC)
python experiments/run_quantum_toy.py

# 4. Classical GCN baseline on a QM9 subset
#    Downloads QM9 on first run (~230 MB, processed once — takes a few minutes).
python experiments/run_gnn_baseline.py

# 5. Full test suite
pytest -q
```

The QM9-subset smoke test (`tests/test_qm9_smoke.py`) runs the real data path in a few
seconds, but **skips** until QM9 has been downloaded once (via step 4). The
no-download check in step 1 is the sub-minute end-to-end verification.

---

## Current Status

**Done**
- Environment and dependencies pinned to a working setup
- SMILES → molecular graph pipeline (RDKit featurization, undirected edges)
- QM9 loader with subset selection, target selection, and train/val/test split
- Classical **GCN** baseline (3× GCNConv) with a full training loop (early stopping,
  LR scheduling)
- Standalone 4-qubit variational quantum circuit (PennyLane) with **confirmed gradient
  flow** through PyTorch autograd
- Unit tests + an offline end-to-end smoke test (all passing)
- Molecular-graph visualization utilities

**Not done yet (planned)**
- **Integrating the quantum circuit into the GNN** as a node-feature encoder — this is
  the central research step and is not implemented; the circuit is currently standalone
- A `GINConv` baseline variant (only `GCNConv` exists today)
- Any training at scale, benchmarking, or results — **there are none**

---

## Roadmap

1. **Quantum node encoder** — wrap `src/quantum/circuit.py` so it maps atom feature
   vectors to PauliZ-expectation embeddings, and insert it before GNN message passing.
2. **Matched comparison** — benchmark the hybrid model against a classical encoder of
   equal parameter count, so any effect is attributable to the quantum part rather than
   added capacity.
3. **Stronger baselines** — add a `GINConv` variant and proper target normalization.
4. **Scale up** — move from the 1k-molecule subset to the full QM9 with multi-seed runs
   and reported error bars.

---

## Known issues / notes

- **QM9 target units:** PyTorch Geometric returns QM9 `homo`/`lumo`/`gap` in **eV**, but
  `src/data/dataset.py` and `experiments/run_gnn_baseline.py` currently label/print them
  as "Ha" (Hartree). The numbers are eV; the label is wrong. (Flagged, not yet fixed.)
- **Device:** `src/models/train.py` selects CUDA-or-CPU and does not use Apple MPS, so on
  Apple Silicon it trains on CPU. Fine for the small subsets used here.
- **No target normalization** in the baseline training loop yet, so raw-scale MAE values
  are large; add standardization before drawing any conclusions.

---

## License

_No license chosen yet — add one before making this repository public._
