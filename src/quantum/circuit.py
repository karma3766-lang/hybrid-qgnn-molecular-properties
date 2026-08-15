"""
Differentiable quantum circuit prototype using PennyLane.

This module is a standalone proof-of-concept confirming that:
  1. PennyLane with default.qubit works correctly.
  2. Gradients flow through the quantum circuit via PyTorch autograd.
  3. Angle encoding + hardware-efficient ansatz can encode feature vectors.

This module is intentionally NOT integrated with the GNN. Integration
is planned for Week 3 (Quantum Node Encoder).

TODO (Week 3): Connect this circuit as a node-level encoder that ingests
atom feature vectors and returns PauliZ expectation values as node
embeddings for the GNN. See src/quantum/node_encoder.py (to be created).
"""

from typing import List

import pennylane as qml
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Circuit definition
# ---------------------------------------------------------------------------

N_QUBITS = 4
N_LAYERS = 2  # number of entangling ansatz repetitions

_dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(_dev, interface="torch", diff_method="backprop")
def _quantum_circuit(features: torch.Tensor, weights: torch.Tensor) -> List:
    """
    4-qubit parameterized quantum circuit.

    Encoding:
        Angle encoding — each feature is loaded via RY rotation on one qubit.
        The feature vector must have exactly N_QUBITS elements.

    Ansatz (hardware-efficient, repeated N_LAYERS times):
        - RY(theta) on each qubit (trainable weights)
        - CNOT entangling ladder: qubit 0→1, 1→2, 2→3

    Measurement:
        PauliZ expectation value on each qubit.
        Returns a list of N_QUBITS scalar tensors.

    Args:
        features: Input feature vector [N_QUBITS]. Encodes atom/bond data.
        weights:  Trainable circuit parameters [N_LAYERS, N_QUBITS].

    Returns:
        List of N_QUBITS PauliZ expectation values (each a scalar tensor).
    """
    # --- Angle encoding ---
    for i in range(N_QUBITS):
        qml.RY(features[i], wires=i)

    # --- Hardware-efficient ansatz ---
    for layer in range(N_LAYERS):
        # Parameterized rotations
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i], wires=i)
        # Entanglement: CNOT ladder
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i + 1])

    # --- Measurement ---
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


# ---------------------------------------------------------------------------
# PyTorch Module wrapper
# ---------------------------------------------------------------------------

class QuantumCircuit(nn.Module):
    """
    PyTorch Module wrapping the 4-qubit PennyLane circuit.

    Exposes trainable ``weights`` as an ``nn.Parameter`` so the circuit
    participates fully in PyTorch autograd and can be optimised with any
    standard optimizer.

    Args:
        n_qubits: Number of qubits (must equal N_QUBITS = 4 for this circuit).
        n_layers: Number of entangling ansatz repetitions.
    """

    def __init__(self, n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS) -> None:
        super().__init__()
        if n_qubits != N_QUBITS:
            raise ValueError(
                f"This circuit is fixed at {N_QUBITS} qubits. "
                "Changing qubit count requires modifying circuit.py."
            )
        # Initialise near zero to avoid barren-plateau-like issues at this scale.
        self.weights = nn.Parameter(
            torch.randn(n_layers, n_qubits) * 0.01
        )
        self.n_qubits = n_qubits

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Run the circuit on a batch of feature vectors.

        Args:
            features: [batch_size, n_qubits] or [n_qubits].

        Returns:
            Expectation values [batch_size, n_qubits] or [n_qubits].
        """
        # Handle single sample
        if features.dim() == 1:
            expvals = _quantum_circuit(features, self.weights)
            return torch.stack(expvals)

        # Batched: run circuit per sample (PennyLane default.qubit does not
        # natively vectorise — batching is done with a Python loop here).
        outputs = []
        for i in range(features.shape[0]):
            expvals = _quantum_circuit(features[i], self.weights)
            outputs.append(torch.stack(expvals))
        return torch.stack(outputs)  # [batch_size, n_qubits]
