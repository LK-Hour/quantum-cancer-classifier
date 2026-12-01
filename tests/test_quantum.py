"""Fast checks of the quantum parts (PennyLane circuits, noise, mitigation, Circuit Lab) and the OOD detector.

    uv run --group dev pytest -q          # a few seconds; no dataset or GPU needed
"""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcancer import error_mitigation as qem  # noqa: E402
from qcancer.circuit_lab_simulator import simulate  # noqa: E402
from qcancer.ood import OODDetector  # noqa: E402
from qcancer.quantum_circuits import VQC, device_name, variational_circuit, vqc_params  # noqa: E402


def make_vqc(n=4, n_out=1, entangler="CNOT", seed=0):
    torch.manual_seed(seed)
    return VQC(n, n_out=n_out, entangler=entangler).eval()


def rand_z(n, count=6, seed=0):
    return np.random.default_rng(seed).normal(size=(count, n)).astype(np.float32)


# ------------------------------------------------------------------ circuit structure
@pytest.mark.parametrize("n", [4, 6, 12])
@pytest.mark.parametrize("ring", ["CNOT", "CZ"])
def test_circuit_gates(n, ring):
    with qml.queuing.AnnotatedQueue() as q:
        variational_circuit(torch.zeros(n), torch.zeros(2, n, 2), entangler=ring)
    ops = qml.tape.QuantumScript.from_queue(q).operations
    names = [op.name for op in ops]
    assert len(ops) == n + 2 * (2 * n + n)                       # encoding + 2 layers x (RY, RZ, ring)
    assert names.count(ring) == 2 * n and names.count("RY") == 3 * n and names.count("RZ") == 2 * n
    ring_pairs = [tuple(op.wires) for op in ops if op.name == ring]
    assert ring_pairs[:n] == [(c, (c + 1) % n) for c in range(n)]


def test_parameter_counts():
    assert vqc_params(6, 1) == 26 and vqc_params(6, 9) == 87      # numbers quoted in the report
    for n, n_out in [(6, 1), (6, 9)]:
        model = VQC(n, n_out=n_out)
        assert sum(p.numel() for p in model.parameters()) == vqc_params(n, n_out)


def test_device_routing():
    assert device_name(6) == "default.qubit" and device_name(12) == "lightning.qubit"
    assert device_name(6, p=0.01) == "default.mixed" and device_name(8, readout=0.02) == "default.mixed"
    assert device_name(10, p=0.01) == "qiskit.aer" and device_name(12, p=0.01) == "qiskit.aer"


# ------------------------------------------------------------------ ideal simulation
@pytest.mark.parametrize("ring", ["CNOT", "CZ"])
def test_ideal_expectations_are_valid(ring):
    model = make_vqc(4, n_out=3, entangler=ring)
    with torch.no_grad():
        ev = model.expvals(torch.as_tensor(rand_z(4))).numpy()
    assert ev.shape == (6, 4) and np.all(np.abs(ev) <= 1 + 1e-6)


def test_noise_free_device_equals_noisy_device_at_zero_error():
    """default.qubit (state vector) and default.mixed (density matrix) must agree when no noise is switched on."""
    model, z = make_vqc(4), rand_z(4)
    angles = (np.pi / 2) * np.tanh(z)
    weights = model.weights.detach().numpy()

    def run(device_name):
        @qml.qnode(qml.device(device_name, wires=4))
        def circuit(a, w):
            variational_circuit(a, w)
            return qml.expval(qml.PauliZ(0))
        return np.array([float(circuit(row, weights)) for row in angles])

    ideal = qem.run_expvals(model, z, 0.0, 0.0)[:, 0]
    assert np.allclose(ideal, run("default.qubit"), atol=1e-5)
    assert np.allclose(ideal, run("default.mixed"), atol=1e-5)


# ------------------------------------------------------------------ circuit lab
def test_circuit_lab_bell_pair():
    cols = [{"gates": [{"g": "H", "q": [0]}]}, {"gates": [{"g": "CNOT", "q": [0, 1]}]}]
    out = simulate(2, cols, shots=2000, seed=1)
    probs = out["steps"][-1]["probs"]                                # index = basis state |q0 q1>
    assert probs[0] == pytest.approx(0.5, abs=1e-4) and probs[3] == pytest.approx(0.5, abs=1e-4)
    assert len(out["measurement"]["samples"]) > 0 and set(out["measurement"]["samples"]) <= {"00", "11"}


def test_circuit_lab_cz_bell_pair():
    """H H, CZ, H on qubit 1 is the same Bell pair, built with the CZ gate."""
    cols = [{"gates": [{"g": "H", "q": [0]}, {"g": "H", "q": [1]}]}, {"gates": [{"g": "CZ", "q": [0, 1]}]},
            {"gates": [{"g": "H", "q": [1]}]}]
    probs = simulate(2, cols)["steps"][-1]["probs"]
    assert probs[0] == pytest.approx(0.5, abs=1e-4) and probs[3] == pytest.approx(0.5, abs=1e-4)


# ------------------------------------------------------------------ error mitigation
def test_richardson_weights():
    w = qem.richardson_weights(qem.SCALES)
    assert np.allclose(w, [15 / 8, -5 / 4, 3 / 8]) and w.sum() == pytest.approx(1.0)


def test_folding_keeps_the_ideal_result():
    """U (U^dagger U)^k computes the same thing as U: only the number of noisy gates grows."""
    model, z = make_vqc(4), rand_z(4)
    base = qem.run_expvals(model, z, 0.0, 0.0, fold=1)
    for fold in (3, 5):
        assert np.allclose(qem.run_expvals(model, z, 0.0, 0.0, fold=fold), base, atol=1e-5)


def test_readout_correction_inverts_the_confusion_matrix():
    e0, e1 = np.array([0.03, 0.05]), np.array([0.02, 0.04])
    true_z = np.array([[0.6, -0.4]])
    p_one_true = (1 - true_z) / 2
    measured = 1 - 2 * (e0 + p_one_true * (1 - e0 - e1))
    assert np.allclose(qem.correct_readout(measured, e0, e1), true_z)


def test_readout_calibration_matches_the_set_error():
    e0, e1 = qem.calibrate_readout(3, 0.0, 0.04, 0)
    assert np.allclose(e0, 0.04, atol=1e-9) and np.allclose(e1, 0.04, atol=1e-9)
    e0_12, e1_12 = qem.calibrate_readout(12, 0.0, 0.04, 0)                     # per-wire branch, no 12-qubit density matrix
    assert e0_12.shape == (12,) and np.allclose(e0_12, 0.04, atol=1e-9)


def test_mitigation_moves_the_estimate_towards_the_ideal_value():
    model, z = make_vqc(4), rand_z(4, count=8)
    ideal = qem.exact_expvals(model, z, 0.0, 0.0)[:, :1]
    noisy = qem.mitigate(model, z, 0.03, 0.003, 0.0, 0, "none")["ez"]
    zne = qem.mitigate(model, z, 0.03, 0.003, 0.0, 0, "zne")["ez"]
    assert np.abs(zne - ideal).mean() < np.abs(noisy - ideal).mean()
    ro = qem.mitigate(model, z, 0.0, 0.0, 0.05, 0, "none")["ez"]
    rem = qem.mitigate(model, z, 0.0, 0.0, 0.05, 0, "rem")["ez"]
    assert np.abs(rem - ideal).mean() < 1e-6 < np.abs(ro - ideal).mean()


def test_unknown_mitigation_method_is_rejected():
    with pytest.raises(ValueError):
        qem.mitigate(make_vqc(4), rand_z(4), 0.0, 0.0, 0.0, 0, "magic")


# ------------------------------------------------------------------ out-of-distribution detector
def test_ood_detector_flags_far_away_inputs():
    rng = np.random.default_rng(0)
    train, val = rng.normal(size=(500, 8)), rng.normal(size=(200, 8))
    det = OODDetector().fit(train, val)
    assert det.check(rng.normal(size=(1, 8)))["in_distribution"]
    assert not det.check(np.full((1, 8), 8.0))["in_distribution"]
