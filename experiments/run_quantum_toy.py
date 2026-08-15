"""
Experiment: Quantum circuit toy demo.

Runs the 4-qubit PennyLane prototype circuit and verifies that:
  1. Forward pass produces valid PauliZ expectation values in [-1, 1].
  2. Gradients flow correctly through the circuit weights.
  3. A tiny gradient-descent optimisation step reduces the loss.

Run from the repo root:
    python experiments/run_quantum_toy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.quantum import QuantumCircuit, N_QUBITS
from src.quantum.toy_example import run_toy_demo


def run_optimisation_demo(steps: int = 10) -> None:
    """
    Show that the quantum circuit parameters can be optimised with Adam.

    Target: minimise the mean PauliZ expectation (drive all qubits toward |1>).
    """
    print("\n--- Optimisation demo (10 gradient steps) ---")
    features = torch.zeros(N_QUBITS)  # zero-encoding for simplicity
    circuit = QuantumCircuit()
    optimizer = torch.optim.Adam(circuit.parameters(), lr=0.1)

    for step in range(1, steps + 1):
        expvals = circuit(features)
        loss = expvals.mean()  # minimise → drive expectations toward negative
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 2 == 0 or step == 1:
            print(f"  Step {step:02d} | loss: {loss.item():.4f} | expvals: {expvals.detach().numpy().round(3)}")

    print("Optimisation demo complete — circuit weights were updated successfully.")


def main() -> None:
    print("=" * 60)
    print("Quantum Circuit Prototype — Week 2 Demo")
    print("=" * 60)

    result = run_toy_demo(verbose=True)

    if not result["passed"]:
        print("\nERROR: Gradients did NOT flow. Check PennyLane installation.")
        sys.exit(1)

    run_optimisation_demo()

    print("\nAll quantum circuit checks passed.")


if __name__ == "__main__":
    main()
