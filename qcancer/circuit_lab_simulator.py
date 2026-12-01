"""Step-by-step circuit runs for the Circuit Lab, on PennyLane's mixed-state simulator (default.mixed).

The circuit is run once with a qml.Snapshot after every column. From each snapshot's density matrix it records
what a beginner can look at, using PennyLane's quantum-information functions:
  * the Bloch vector of every qubit (qml.math.reduce_dm; length < 1 means entangled and/or noisy),
  * each qubit's entanglement entropy (qml.math.vn_entropy) and the pairwise mutual information
    (qml.math.mutual_info, the "entanglement web"),
  * the probability of every computational-basis outcome,
  * the purity of the whole register (qml.math.purity; drops below 1 only because of noise).
Measurement shots are drawn with qml.sample.

Noise is the project's noise model (qcancer.quantum_circuits.pennylane_noise_model): depolarizing p1 after every
one-qubit gate (default p/10) and p on both qubits after every two-qubit gate. Readout error is a classical bit
flip of each measured bit with probability `readout`; the flips are applied to the sampled bits so the app can show
how many bits were misread (equivalent to a qml.BitFlip channel just before measurement).
"""
import numpy as np
import pennylane as qml

from .quantum_circuits import pennylane_noise_model

MAX_QUBITS = 6
GATES = {"RY": qml.RY, "RZ": qml.RZ, "RX": qml.RX, "H": qml.Hadamard, "X": qml.PauliX, "CNOT": qml.CNOT, "CZ": qml.CZ}
ROTATIONS = {"RY", "RZ", "RX"}


def _queue_column(col, n):
    for g in col["gates"]:
        name, qs = g["g"], [int(q) for q in g["q"]]
        if name not in GATES:
            raise ValueError(f"unknown gate {name}")
        if any(q < 0 or q >= n for q in qs) or len(set(qs)) != len(qs) or len(qs) != (2 if name in ("CNOT", "CZ") else 1):
            raise ValueError(f"bad qubits {qs} for {name}")
        if name in ROTATIONS:
            GATES[name](float(g["theta"]), wires=qs[0])
        else:
            GATES[name](wires=qs)


def _device(n, p, p1):
    dev = qml.device("default.mixed", wires=n)
    return qml.add_noise(dev, pennylane_noise_model(p, p1)) if (p > 0 or p1 > 0) else dev


def _snapshot(rho, n):
    """What the Circuit Lab shows for one density matrix (all quantities from qml.math)."""
    probs = np.clip(np.real(np.diag(rho)), 0, None)
    bloch, ent = [], []
    for q in range(n):
        r = np.asarray(qml.math.reduce_dm(rho, indices=[q]))
        bloch.append([float(2 * r[0, 1].real), float(-2 * r[0, 1].imag), float((r[0, 0] - r[1, 1]).real)])
        ent.append(float(qml.math.vn_entropy(rho, indices=[q], base=2)))
    links = []
    for i in range(n):
        for j in range(i + 1, n):
            mi = float(qml.math.mutual_info(rho, indices0=[i], indices1=[j], base=2))
            links.append([i, j, round(max(mi, 0.0), 4)])
    return {"bloch": [[round(v, 4) for v in b] for b in bloch],
            "entropy": [round(max(e, 0.0), 4) for e in ent],
            "links": links,
            "probs": [round(float(p), 5) for p in probs / max(probs.sum(), 1e-12)],
            "purity": round(float(np.real(qml.math.purity(rho, indices=list(range(n))))), 4)}


def simulate(n, columns, p=0.0, shots=0, seed=0, max_samples=48, p1=None, readout=0.0):
    """Run `columns` (list of {"gates": [...]}) and return one snapshot per column plus measurement samples.

    p: depolarizing probability after two-qubit gates, p1 after one-qubit gates (default p/10),
    readout: probability that each measured bit is reported flipped."""
    p1 = p / 10.0 if p1 is None else p1
    if not 1 <= n <= MAX_QUBITS:
        raise ValueError(f"1-{MAX_QUBITS} qubits supported")
    dev = _device(n, p, p1)

    @qml.qnode(dev)
    def stepwise():
        qml.Snapshot("step0")
        for k, col in enumerate(columns):
            _queue_column(col, n)
            qml.Snapshot(f"step{k + 1}")
        return qml.density_matrix(wires=range(n))

    states = qml.snapshots(stepwise)()
    steps = [_snapshot(np.asarray(states[f"step{k}"]), n) for k in range(len(columns) + 1)]

    exact_z = [b[2] for b in steps[-1]["bloch"]]
    measurement = {"shots": int(shots), "readout": readout, "exact_z": exact_z,
                   "meas_z": [round((1 - 2 * readout) * z, 4) for z in exact_z]}   # <Z> after a bit flip r
    if shots:
        @qml.qnode(dev)
        def sampled():
            for col in columns:
                _queue_column(col, n)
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
    return {"n": n, "steps": steps, "measurement": measurement}


def model_columns(angles, weights, entangler="CNOT"):
    """The project's circuit as Circuit Lab columns: angle encoding, then per layer RY, RZ and a CNOT (or CZ) ring."""
    n_layers, n = weights.shape[0], weights.shape[1]
    cols = [{"kind": "encode", "label": "Encode features", "layer": 0,
             "gates": [{"g": "RY", "q": [q], "theta": round(float(angles[q]), 5), "role": "data"} for q in range(n)]}]
    for layer in range(n_layers):
        for k, name in enumerate(["RY", "RZ"]):
            cols.append({"kind": "rotate", "label": f"Layer {layer + 1} · trainable {name}", "layer": layer + 1,
                         "gates": [{"g": name, "q": [q], "theta": round(float(weights[layer, q, k]), 5),
                                    "role": "weight"} for q in range(n)]})
        for c in range(n):
            t = (c + 1) % n
            cols.append({"kind": "entangle", "label": f"Layer {layer + 1} · {entangler} q{c}→q{t}",
                         "layer": layer + 1, "gates": [{"g": entangler, "q": [c, t]}]})
    return cols
