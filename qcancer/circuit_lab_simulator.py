"""Step-by-step circuit runs for the Circuit Lab, on PennyLane, for any circuit of 1-12 qubits.

The circuit is a list of columns built from the reusable blocks in qcancer.quantum_circuits (encoding_block,
rotation_block, entangling_ring, ...), so the same code draws and simulates a 6-qubit CNOT ring or a 12-qubit CZ ring.
It is run once with a qml.Snapshot after every column. From each snapshot it records what a beginner can look at,
using PennyLane's quantum-information functions on one- and two-qubit reduced states:
  * the Bloch vector of every qubit (length < 1 means entangled and/or noisy),
  * each qubit's entanglement entropy (qml.math.vn_entropy) and the pairwise mutual information
    (qml.math.mutual_info, the "entanglement web"),
  * the probability of every computational-basis outcome,
  * the purity of the whole register (qml.math.purity; drops below 1 only because of noise).
Measurement shots are drawn with qml.sample.

Which PennyLane device runs the steps:
    no gate noise          default.qubit   state vector (2^n numbers): fast for every size
    gate noise, n <= 8     default.mixed   exact density matrix (4^n numbers)
    gate noise, n >= 10    default.qubit   the step-by-step states are shown without noise (an exact 12-qubit noisy
                                           run needs 16.7 M numbers per step, minutes on a CPU); the measured shots
                                           still include gate noise: they come from Qiskit Aer, like the classifier.
Noise is the project's noise model (qcancer.quantum_circuits.pennylane_noise_model / qiskit_noise_model). Readout
error is a classical bit flip of each measured bit with probability `readout`, applied to the sampled bits so the
app can show how many bits were misread (equivalent to a qml.BitFlip channel just before measurement).
"""
import numpy as np
import pennylane as qml

from .quantum_circuits import (AER_DEFAULT_SHOTS, EXACT_NOISE_MAX_QUBITS, GATES, apply_column, classifier_columns,
                               pennylane_noise_model, qiskit_noise_model)

MAX_QUBITS = 12
TWO_QUBIT = {"CNOT", "CZ"}


def _check_column(col, n):
    for g in col["gates"]:
        name, qs = g["g"], [int(q) for q in g["q"]]
        if name not in GATES:
            raise ValueError(f"unknown gate {name}")
        if any(q < 0 or q >= n for q in qs) or len(set(qs)) != len(qs) or len(qs) != (2 if name in TWO_QUBIT else 1):
            raise ValueError(f"bad qubits {qs} for {name}")
        if name not in TWO_QUBIT and name in ("RY", "RZ", "RX") and g.get("theta") is None:
            raise ValueError(f"{name} needs an angle")


def _queue(col):
    apply_column({"gates": [{**g, "q": [int(q) for q in g["q"]],
                             "theta": None if g.get("theta") is None else float(g["theta"])} for g in col["gates"]]})


def _snapshot(state, n, mixed):
    """What the Circuit Lab shows for one state (a density matrix if `mixed`, else a state vector)."""
    reduce = qml.math.reduce_dm if mixed else qml.math.reduce_statevector
    probs = np.real(np.diag(state)) if mixed else np.abs(np.asarray(state)) ** 2
    probs = np.clip(probs, 0, None)
    bloch, ent = [], []
    for q in range(n):
        r = np.asarray(reduce(state, indices=[q]))
        bloch.append([float(2 * r[0, 1].real), float(-2 * r[0, 1].imag), float((r[0, 0] - r[1, 1]).real)])
        ent.append(float(qml.math.vn_entropy(r, indices=[0], base=2)))
    links = []
    for i in range(n):
        for j in range(i + 1, n):
            rij = reduce(state, indices=[i, j])
            mi = float(qml.math.mutual_info(rij, indices0=[0], indices1=[1], base=2))
            links.append([i, j, round(max(mi, 0.0), 4)])
    purity = float(np.real(qml.math.purity(state, indices=list(range(n))))) if mixed else 1.0
    return {"bloch": [[round(v, 4) for v in b] for b in bloch],
            "entropy": [round(max(e, 0.0), 4) for e in ent],
            "links": links,
            "probs": [round(float(p), 5) for p in probs / max(probs.sum(), 1e-12)],
            "purity": round(purity, 4)}


def simulate(n, columns, p=0.0, shots=0, seed=0, max_samples=48, p1=None, readout=0.0):
    """Run `columns` (list of {"gates": [...]}) and return one snapshot per column plus measurement samples.

    p: depolarizing probability after two-qubit gates, p1 after one-qubit gates (default p/10),
    readout: probability that each measured bit is reported flipped."""
    p1 = p / 10.0 if p1 is None else p1
    if not 1 <= n <= MAX_QUBITS:
        raise ValueError(f"1-{MAX_QUBITS} qubits supported")
    for col in columns:
        _check_column(col, n)
    gate_noise = p > 0 or p1 > 0
    mixed = gate_noise and n <= EXACT_NOISE_MAX_QUBITS
    if mixed:
        dev, states_on = qml.add_noise(qml.device("default.mixed", wires=n), pennylane_noise_model(p, p1)), "default.mixed"
    else:
        dev, states_on = qml.device("default.qubit", wires=n), "default.qubit"

    @qml.qnode(dev)
    def stepwise():
        qml.Snapshot("step0")
        for k, col in enumerate(columns):
            _queue(col)
            qml.Snapshot(f"step{k + 1}")
        return qml.probs(wires=range(n))

    states = qml.snapshots(stepwise)()
    steps = [_snapshot(np.asarray(states[f"step{k}"]), n, mixed) for k in range(len(columns) + 1)]

    # shots: same device as the steps, except gate noise above 8 qubits, which is sampled on Qiskit Aer
    sample_dev, samples_on = dev, states_on
    if gate_noise and not mixed:
        sample_dev = qml.device("qiskit.aer", wires=n, noise_model=qiskit_noise_model(p, p1, 0.0), optimization_level=0)
        samples_on = "qiskit.aer"
        shots = int(shots) or AER_DEFAULT_SHOTS            # Aer always samples

    exact_z = [b[2] for b in steps[-1]["bloch"]]
    measurement = {"shots": int(shots), "readout": readout, "exact_z": exact_z,
                   "meas_z": [round((1 - 2 * readout) * z, 4) for z in exact_z]}   # <Z> after a bit flip r
    if shots:
        @qml.qnode(sample_dev)
        def sampled():
            for col in columns:
                _queue(col)
            return qml.sample(wires=range(n))

        bits = np.asarray(qml.set_shots(sampled, int(shots))(), dtype=int).reshape(int(shots), n)
        rng = np.random.default_rng(seed)
        flips = 0
        if readout > 0:
            flip = rng.random(bits.shape) < readout
            flips = int(flip.sum())
            bits = bits ^ flip
        outcomes = (bits << (n - 1 - np.arange(n))[None, :]).sum(1)
        ones = bits.sum(0)
        measurement.update({
            "samples": [format(int(o), f"0{n}b") for o in outcomes[:max_samples]],
            "ones": [int(v) for v in ones],
            "est_z": [round(float(1 - 2 * v / shots), 4) for v in ones],
            "flipped_bits": flips,
        })
    return {"n": n, "steps": steps, "measurement": measurement,
            "simulator": {"states": states_on, "samples": samples_on, "noisy_states": mixed or not gate_noise}}


def model_columns(angles, weights, entangler="CNOT"):
    """The trained classifier as Circuit Lab columns, for any qubit count and a CNOT or CZ ring
    (the same blocks PennyLane runs, qcancer.quantum_circuits.classifier_columns), with plain-float angles."""
    cols = classifier_columns(np.asarray(angles, dtype=float), np.asarray(weights, dtype=float), entangler)
    for col in cols:
        for g in col["gates"]:
            if g.get("theta") is not None:
                g["theta"] = round(float(g["theta"]), 5)
            else:
                g.pop("theta", None)
            if g.get("role") is None:
                g.pop("role", None)
    return cols
