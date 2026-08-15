"""
Tests for the quantum circuit prototype (src/quantum/circuit.py).
"""

import pytest
import torch

from src.quantum.circuit import N_QUBITS, QuantumCircuit


class TestQuantumCircuitConstruction:
    def test_default_construction(self):
        circuit = QuantumCircuit()
        assert isinstance(circuit, QuantumCircuit)

    def test_weights_shape(self):
        from src.quantum.circuit import N_LAYERS
        circuit = QuantumCircuit()
        assert circuit.weights.shape == (N_LAYERS, N_QUBITS)

    def test_weights_are_parameter(self):
        circuit = QuantumCircuit()
        assert isinstance(circuit.weights, torch.nn.Parameter)

    def test_wrong_qubit_count_raises(self):
        with pytest.raises(ValueError):
            QuantumCircuit(n_qubits=8)


class TestForwardPass:
    @pytest.fixture
    def circuit(self):
        return QuantumCircuit()

    def test_single_sample_output_shape(self, circuit):
        features = torch.zeros(N_QUBITS)
        out = circuit(features)
        assert out.shape == (N_QUBITS,)

    def test_batch_output_shape(self, circuit):
        batch_size = 3
        features = torch.zeros(batch_size, N_QUBITS)
        out = circuit(features)
        assert out.shape == (batch_size, N_QUBITS)

    def test_output_in_valid_range(self, circuit):
        """PauliZ expectation values must lie in [-1, 1]."""
        features = torch.rand(N_QUBITS) * torch.pi
        out = circuit(features)
        assert (out >= -1.0 - 1e-5).all() and (out <= 1.0 + 1e-5).all()

    def test_no_nan_output(self, circuit):
        features = torch.randn(N_QUBITS)
        out = circuit(features)
        assert not torch.isnan(out).any()


class TestGradients:
    def test_gradients_flow_through_weights(self):
        """
        Core check: backpropagation through the quantum circuit must
        produce non-zero gradients on the trainable weights.
        """
        circuit = QuantumCircuit()
        features = torch.tensor([0.5, 1.0, -0.3, 0.8])
        out = circuit(features)
        loss = out.mean()
        loss.backward()

        assert circuit.weights.grad is not None, "No gradient computed for weights"
        assert circuit.weights.grad.norm().item() > 0, "Gradient is zero — backprop failed"

    def test_gradient_norm_is_finite(self):
        circuit = QuantumCircuit()
        features = torch.rand(N_QUBITS)
        loss = circuit(features).mean()
        loss.backward()
        assert torch.isfinite(circuit.weights.grad).all()

    def test_optimiser_step_changes_weights(self):
        """Weights should change after one Adam step."""
        circuit = QuantumCircuit()
        initial_weights = circuit.weights.data.clone()
        optimizer = torch.optim.Adam(circuit.parameters(), lr=0.1)

        features = torch.rand(N_QUBITS)
        loss = circuit(features).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert not torch.allclose(circuit.weights.data, initial_weights), (
            "Weights unchanged after optimisation step"
        )


class TestToyDemo:
    def test_toy_demo_passes(self):
        from src.quantum.toy_example import run_toy_demo
        result = run_toy_demo(verbose=False)
        assert result["passed"], "Toy demo gradient check failed"
        assert result["grad_norm"] > 0
        assert result["expvals"].shape == (N_QUBITS,)
