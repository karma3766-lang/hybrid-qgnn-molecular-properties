"""
Toy quantum circuit demo.

Encodes a small 4-element feature vector (simulating atom features),
runs the 4-qubit PQC, and verifies that gradients flow correctly back
through the circuit parameters.

Run directly:
    python src/quantum/toy_example.py
"""

import torch

from .circuit import QuantumCircuit, N_QUBITS


def run_toy_demo(verbose: bool = True) -> dict:
    """
    Run the quantum toy circuit on a fixed feature vector and verify gradients.

    The feature vector represents (atomic_number, degree, formal_charge,
    is_aromatic) normalised to [-pi, pi] for meaningful angle encoding.

    Returns:
        dict with keys 'expvals' (tensor), 'grad_norm' (float), 'passed' (bool).
    """
    # Normalised atom features for a carbon atom in benzene:
    # atomic_number=6, degree=2, formal_charge=0, is_aromatic=1
    raw = torch.tensor([6.0, 2.0, 0.0, 1.0])
    # Scale to [-pi, pi] (simple linear normalisation for demo purposes)
    features = (raw / raw.abs().max()) * torch.pi

    circuit = QuantumCircuit(n_qubits=N_QUBITS)
    optimizer = torch.optim.Adam(circuit.parameters(), lr=0.01)

    # Single forward pass
    expvals = circuit(features)

    # Compute a scalar loss (mean of expectation values) and backpropagate
    loss = expvals.mean()
    optimizer.zero_grad()
    loss.backward()

    grad = circuit.weights.grad
    grad_norm = grad.norm().item() if grad is not None else 0.0
    gradients_flow = grad is not None and grad_norm > 0.0

    if verbose:
        print("=" * 50)
        print("Quantum Toy Circuit Demo")
        print("=" * 50)
        print(f"Input features (scaled):  {features.detach().numpy().round(3)}")
        print(f"PauliZ expectation values: {expvals.detach().numpy().round(4)}")
        print(f"Loss (mean expval):         {loss.item():.4f}")
        print(f"Gradient norm (weights):   {grad_norm:.6f}")
        print(f"Gradients flow correctly:  {gradients_flow}")
        print("=" * 50)

    return {
        "expvals": expvals.detach(),
        "grad_norm": grad_norm,
        "passed": gradients_flow,
    }


if __name__ == "__main__":
    result = run_toy_demo(verbose=True)
    status = "PASSED" if result["passed"] else "FAILED"
    print(f"\nGradient check: {status}")
