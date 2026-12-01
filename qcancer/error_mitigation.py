"""Quantum error mitigation (QEM) for the trained 6-12 qubit VQCs (course Chapter 5, "Quantum Error Mitigation"), with PennyLane.

Mitigation does not fix the hardware and uses no extra qubits (unlike error correction). It spends extra circuit
runs and classical post-processing to estimate what an ideal device would have measured:

  * Readout-error mitigation (REM). Two calibration circuits prepare |0...0> and |1...1> (PauliX on every qubit)
    and are measured on the same noisy device. That gives, per qubit, e0 = P(read 1 | prepared 0) and
    e1 = P(read 0 | prepared 1), i.e. a 2x2 confusion matrix per qubit (the "tensored" model). Inverting it
    corrects every measured <Z>:  P(1)_true = (P(1)_measured - e0) / (1 - e0 - e1),   <Z> = 1 - 2 P(1).
    The X gates of the |1> calibration circuit have their own gate noise, so e1 also absorbs that
    state-preparation error, as on a real device (SPAM).

  * Zero-noise extrapolation (ZNE). The circuit is run at noise scale factors 1, 3, 5 by global unitary folding,
    U -> U (U^dagger U)^k (qcancer.quantum_circuits.variational_circuit, U^dagger from qml.adjoint): same result,
    3x / 5x as many noisy gates. qml.noise.richardson_extrapolate fits a polynomial through the three measured
    <Z> values and evaluates it at scale 0. Readout error is not scaled by folding, so with REM + ZNE the readout
    correction is applied at every scale first.

Costs: REM adds 2 calibration circuits; ZNE triples the circuit runs and amplifies shot noise (Richardson weights
15/8, -5/4, 3/8 -> about 2.3x the standard deviation of a single run with the same shots).
"""
import numpy as np
import pennylane as qml
import torch

from .quantum_circuits import pennylane_noise_model, with_noise

SCALES = (1, 3, 5)
METHODS = ("none", "rem", "zne", "both")
LABELS = {"none": "No mitigation", "rem": "Readout-error mitigation", "zne": "Zero-noise extrapolation",
          "both": "Readout mitigation + ZNE"}


def richardson_weights(scales):
    """Weights w_i with sum_i w_i f(s_i) = value at s = 0 of the polynomial through the points (for display)."""
    s = np.asarray(scales, dtype=float)
    return np.array([np.prod([s[j] / (s[j] - s[i]) for j in range(len(s)) if j != i]) for i in range(len(s))])


def calibrate_readout(n_measured, p1, readout, shots):
    """Run the two calibration circuits on the noisy device; returns per-qubit e0, e1 (exact when shots = 0)."""
    if n_measured > 8:
        # The calibration circuits are product states and every qubit has its own independent noise, so one wire at a
        # time gives the same e0, e1 without a 4^n density matrix (38 s for 12 qubits on one joint device).
        parts = [calibrate_readout(1, p1, readout, shots) for _ in range(n_measured)]
        return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
    dev = qml.device("default.mixed", wires=n_measured)
    if p1 > 0:
        dev = qml.add_noise(dev, pennylane_noise_model(0.0, p1))

    def calibration(prepare_ones):
        if prepare_ones:
            for q in range(n_measured):
                qml.PauliX(wires=q)
        if readout > 0:
            for q in range(n_measured):
                qml.BitFlip(readout, wires=q)
        return [qml.probs(wires=q) for q in range(n_measured)]

    node = qml.QNode(calibration, dev)
    if shots:
        node = qml.set_shots(node, int(shots))
    p_zero = np.array([float(pr[1]) for pr in node(False)])       # read 1 although 0 was prepared
    p_one = np.array([float(pr[0]) for pr in node(True)])         # read 0 although 1 was prepared
    return p_zero, p_one


def correct_readout(ev, e0, e1):
    """Invert the per-qubit confusion matrix on measured <Z> values (last axis = measured qubits)."""
    p1_meas = (1.0 - ev) / 2.0
    p1_true = (p1_meas - e0) / np.maximum(1.0 - e0 - e1, 1e-6)
    return np.clip(1.0 - 2.0 * p1_true, -1.0, 1.0)


def run_expvals(vqc, Z, p, p1, readout=0.0, shots=0, fold=1):
    """Measured <Z> (N, K) of the circuit folded `fold` times on the noisy PennyLane device."""
    m = with_noise(vqc, p, shots or None, p1, readout, fold=fold)
    with torch.no_grad():
        return m.expvals(torch.as_tensor(np.asarray(Z, dtype=np.float32))).numpy().astype(float)


def exact_expvals(vqc, Z, p, p1, fold=1):
    """Noisy <Z> with every gate folded `fold` times (no readout error, exact expectation values)."""
    return run_expvals(vqc, Z, p, p1, 0.0, 0, fold)


def head(vqc, ev):
    """The classical readout after measurement: <Z> values -> class probabilities (binary: P(class 1))."""
    with torch.no_grad():
        logits = vqc.head(torch.as_tensor(np.asarray(ev, dtype=np.float32)))
        return torch.sigmoid(logits).numpy() if vqc.n_out == 1 else torch.softmax(logits, -1).numpy()


def uses(method):
    return method in ("rem", "both"), method in ("zne", "both")


def mitigate(vqc, Z, p, p1=None, readout=0.0, shots=0, method="both", seed=0, measured=None):
    """Mitigated <Z> for a batch of inputs Z (N, n).

    measured: optional {scale: measured <Z>} to reuse (e.g. the scale-1 run the app already measured).
    Returns a dict with the raw and corrected values per scale, the calibration, and the final estimate."""
    if method not in METHODS:
        raise ValueError(f"unknown mitigation method {method!r}")
    np.random.seed(seed)                      # PennyLane's default.mixed samples shots from NumPy's global RNG
    p1 = p / 10.0 if p1 is None else p1
    do_rem, do_zne = uses(method)
    scales = SCALES if do_zne else (1,)
    raw = {}
    for s in scales:
        if measured is not None and s in measured:
            raw[s] = np.asarray(measured[s], dtype=float)
        else:
            raw[s] = run_expvals(vqc, Z, p, p1, readout, shots, fold=s)
    e0 = e1 = None
    if do_rem:
        e0, e1 = calibrate_readout(len(vqc.measured), p1, readout, shots)
        corr = {s: correct_readout(raw[s], e0, e1) for s in scales}
    else:
        corr = raw
    if do_zne:
        final = np.asarray(qml.noise.richardson_extrapolate(list(scales), [corr[s] for s in scales]), dtype=float)
    else:
        final = corr[1]
    return {"method": method, "scales": list(scales), "weights": richardson_weights(scales).tolist(), "raw": raw,
            "corrected": corr, "e0": e0, "e1": e1, "ez": np.clip(final, -1.0, 1.0),
            "circuit_runs": len(scales) + (2 if do_rem else 0),
            "shots_total": (len(scales) + (2 if do_rem else 0)) * shots if shots else 0}
