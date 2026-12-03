"""The variational quantum classifier, built and run with PennyLane (plus Qiskit Aer for large noisy circuits).

Circuit, n qubits, 2 layers (the same for every model in the project):

    encode   RY(pi/2 * tanh(z_q)) on qubit q                       one PCA feature per qubit
    layer    RY(w[l, q, 0]) then RZ(w[l, q, 1]) on every qubit      trainable
             CNOT (or CZ) ring: q -> q+1 mod n for q = 0 .. n-1      entangling
    measure  <Z_0> (binary task) or <Z_q> on every qubit (multi-class task, followed by a linear layer)

Noise model (used for training, evaluation and the device profiles):
    depolarizing channel p1 after every one-qubit gate (default p1 = p / 10),
    depolarizing channel p on each qubit after every two-qubit gate,
    symmetric readout error: a bit flip with probability r just before measurement.
Gate noise is attached at the device level with qml.add_noise (a qml.NoiseModel), so the circuit code stays
noise-free. Readout error is a qml.BitFlip on each measured qubit at the end of the circuit.

Which PennyLane device runs a circuit:
    no noise, n <= 8    default.qubit     batched, backpropagation (fast training)
    no noise, n >= 10   lightning.qubit   C++ statevector simulator, adjoint differentiation
    noise,    n <= 8    default.mixed     exact density matrix, differentiable (noise-aware training)
    noise,    n >= 10   qiskit.aer        Monte-Carlo noise trajectories through pennylane-qiskit (needs shots)
"""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

N_LAYERS = 2
ONE_QUBIT_GATES = ["RY", "RZ", "RX", "Hadamard", "PauliX"]     # PennyLane class names, for the noise model
TWO_QUBIT_GATES = ["CNOT", "CZ"]
EXACT_NOISE_MAX_QUBITS = 8          # default.mixed stores 4^n numbers per image; above this, use Qiskit Aer
LIGHTNING_MIN_QUBITS = 10           # lightning.qubit is faster than default.qubit from here on
AER_DEFAULT_SHOTS = 1000            # Aer always samples: used when exact noisy values are asked for at n >= 10


# ---------------------------------------------------------------- circuit -------------------------
def feature_angles(z):
    """PCA features -> rotation angles in (-pi/2, pi/2)."""
    return (np.pi / 2) * torch.tanh(torch.as_tensor(z, dtype=torch.float32))


def variational_circuit(angles, weights, entangler="CNOT", fold=1, readout=0.0, measured=()):
    """Queue the classifier's gates. angles: (n,) or a batch (B, n); weights: (layers, n, 2).

    fold (odd): global unitary folding for zero-noise extrapolation, U -> U (U^dagger U)^((fold-1)/2). The circuit
        computes the same thing, but runs fold x as many noisy gates. U^dagger is built by qml.adjoint.
    readout: bit-flip probability applied to the `measured` qubits just before measurement (readout error)."""
    _gates(angles, weights, entangler)
    for _ in range((fold - 1) // 2):
        qml.adjoint(_gates, lazy=False)(angles, weights, entangler)
        _gates(angles, weights, entangler)
    if readout > 0:
        for q in measured:
            qml.BitFlip(readout, wires=q)


def _gates(angles, weights, entangler):
    for column in classifier_columns(angles, weights, entangler):
        apply_column(column)


# ---------------------------------------------------------------- reusable circuit blocks ---------
# Every circuit in the project (any number of qubits, CNOT or CZ ring) is assembled from these blocks.
# A column is {"kind", "label", "layer", "gates": [{"g": name, "q": [wires], "theta": angle or None, "role"}]}:
# the same description is queued on a PennyLane device (apply_column) and drawn by the web app's Circuit Lab.
GATES = {"RY": qml.RY, "RZ": qml.RZ, "RX": qml.RX, "H": qml.Hadamard, "X": qml.PauliX, "CNOT": qml.CNOT, "CZ": qml.CZ}
ROTATIONS = {"RY", "RZ", "RX"}
ENTANGLERS = ("CNOT", "CZ")


def ring_pairs(n):
    """(control, target) of a ring on n qubits: q -> q+1 mod n (no ring on a single qubit, one link for two)."""
    return [(c, (c + 1) % n) for c in range(n if n > 2 else n - 1)]


def encoding_block(angles, n):
    """Angle encoding: RY(angle_q) on every qubit q. angles may be a batch (..., n)."""
    return [{"kind": "encode", "label": "Encode features", "layer": 0,
             "gates": [{"g": "RY", "q": [q], "theta": angles[..., q], "role": "data"} for q in range(n)]}]


def rotation_block(layer_weights, layer, gate, k):
    """One trainable rotation column: `gate`(layer_weights[q, k]) on every qubit."""
    return [{"kind": "rotate", "label": f"Layer {layer}: trainable {gate}", "layer": layer,
             "gates": [{"g": gate, "q": [q], "theta": layer_weights[q, k], "role": "weight"}
                       for q in range(layer_weights.shape[0])]}]


def entangling_ring(n, entangler, layer):
    """The entangling ring, one two-qubit gate per column (so the Circuit Lab can animate each link)."""
    if entangler not in ENTANGLERS:
        raise ValueError(f"entangler must be one of {ENTANGLERS}")
    arrow = "→" if entangler == "CNOT" else "–"
    return [{"kind": "entangle", "label": f"Layer {layer}: {entangler} q{c}{arrow}q{t}", "layer": layer,
             "gates": [{"g": entangler, "q": [c, t]}]} for c, t in ring_pairs(n)]


def variational_layer(layer_weights, layer, entangler):
    """One trainable layer: RY on every qubit, RZ on every qubit, then the CNOT / CZ ring."""
    n = layer_weights.shape[0]
    return (rotation_block(layer_weights, layer, "RY", 0) + rotation_block(layer_weights, layer, "RZ", 1)
            + entangling_ring(n, entangler, layer))


def classifier_columns(angles, weights, entangler="CNOT"):
    """The whole classifier for any qubit count n = weights.shape[1] and any number of layers = weights.shape[0]."""
    n = weights.shape[1]
    cols = encoding_block(angles, n)
    for layer in range(weights.shape[0]):
        cols += variational_layer(weights[layer], layer + 1, entangler)
    return cols


def apply_column(column):
    """Queue one column's gates on the active PennyLane circuit."""
    for g in column["gates"]:
        op = GATES[g["g"]]
        if g["g"] in ROTATIONS:
            op(g["theta"], wires=g["q"][0])
        else:
            op(wires=g["q"])


# ---------------------------------------------------------------- noise models --------------------
def pennylane_noise_model(p=0.0, p1=None):
    """qml.NoiseModel: a depolarizing channel after every one- and two-qubit gate."""
    p1 = p / 10.0 if p1 is None else p1

    def one_qubit_noise(op, **kw):
        qml.DepolarizingChannel(p1, wires=op.wires[0])

    def two_qubit_noise(op, **kw):
        for w in op.wires:
            qml.DepolarizingChannel(p, wires=w)

    gates = {}
    if p1 > 0:
        gates[qml.noise.op_in(ONE_QUBIT_GATES)] = one_qubit_noise
    if p > 0:
        gates[qml.noise.op_in(TWO_QUBIT_GATES)] = two_qubit_noise
    return qml.NoiseModel(gates)


def qiskit_noise_model(p=0.0, p1=None, readout=0.0):
    """The same noise model for Qiskit Aer. Qiskit's depolarizing parameter is 4/3 x PennyLane's p."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    p1 = p / 10.0 if p1 is None else p1
    nm = NoiseModel(basis_gates=["ry", "rz", "rx", "h", "x", "cx", "cz"])
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(4 * p1 / 3, 1), ["ry", "rz", "rx", "h", "x"])
    if p > 0:
        e = depolarizing_error(4 * p / 3, 1)
        nm.add_all_qubit_quantum_error(e.tensor(e), ["cx", "cz"])
    if readout > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
    return nm


def is_noisy(p, p1, readout):
    return p > 0 or (p1 or 0) > 0 or readout > 0


def device_name(n, p=0.0, p1=None, readout=0.0):
    """Which PennyLane device runs an n-qubit circuit with this noise (see the module docstring)."""
    if not is_noisy(p, p1, readout):
        return "lightning.qubit" if n >= LIGHTNING_MIN_QUBITS else "default.qubit"
    return "default.mixed" if n <= EXACT_NOISE_MAX_QUBITS else "qiskit.aer"


def make_device(n, p=0.0, p1=None, readout=0.0):
    """(PennyLane device, diff_method, name) for an n-qubit circuit with this noise."""
    name = device_name(n, p, p1, readout)
    if name == "lightning.qubit":
        return qml.device("lightning.qubit", wires=n), "adjoint", name
    if name == "default.qubit":
        return qml.device("default.qubit", wires=n), "backprop", name
    if name == "default.mixed":
        return qml.add_noise(qml.device("default.mixed", wires=n), pennylane_noise_model(p, p1)), "backprop", name
    dev = qml.device("qiskit.aer", wires=n, noise_model=qiskit_noise_model(p, p1, readout), optimization_level=0)
    return dev, None, name


# ---------------------------------------------------------------- classifier ----------------------
class VQC(nn.Module):
    """Hybrid classifier: PennyLane QNode (the circuit above) + a classical readout.

    p, p1, readout: noise of the simulator the model runs on (p > 0 during noise-aware training).
    shots: None = exact expectation values; an integer = estimate every <Z> from that many measurements.
    n_out = 1: logit = scale * <Z_0> + bias.  n_out > 1: logits = Linear(<Z_0>, ..., <Z_{n-1}>).
    """

    def __init__(self, n_qubits=6, n_out=1, n_layers=N_LAYERS, entangler="CNOT", p=0.0, p1=None, readout=0.0,
                 shots=None, fold=1):
        super().__init__()
        self.n, self.n_layers, self.n_out, self.entangler = n_qubits, n_layers, n_out, entangler
        self.p, self.p1, self.readout_err, self.shots = p, (p / 10.0 if p1 is None else p1), readout, shots
        if fold < 1 or fold % 2 == 0:
            raise ValueError("fold must be an odd integer >= 1")
        self.fold = int(fold)
        self.measured = [0] if n_out == 1 else list(range(n_qubits))
        self.weights = nn.Parameter(torch.empty(n_layers, n_qubits, 2).uniform_(-np.pi, np.pi))
        if n_out == 1:
            self.scale = nn.Parameter(torch.tensor(2.0))
            self.bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.readout = nn.Linear(n_qubits, n_out)
        self._qnode = None

    # QNodes hold a device and cannot be pickled: rebuild them after unpickling / in worker processes
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_qnode"] = None
        return state

    @property
    def device_name(self):
        return device_name(self.n, self.p, self.p1, self.readout_err)

    def qnode(self):
        if self._qnode is None:
            dev, diff, name = make_device(self.n, self.p, self.p1, self.readout_err)
            measured, entangler, fold = self.measured, self.entangler, self.fold
            use_probs = name in ("default.mixed", "qiskit.aer")
            ro = self.readout_err if name == "default.mixed" else 0.0     # Aer applies readout error itself

            def circuit(angles, weights):
                variational_circuit(angles, weights, entangler, fold, ro, measured)
                # noisy devices: one-qubit outcome probabilities, <Z> = P(0) - P(1) (much faster on default.mixed);
                # ideal devices: expectation values (lightning.qubit's adjoint gradients need them)
                if use_probs:
                    return [qml.probs(wires=q) for q in measured]
                return [qml.expval(qml.PauliZ(q)) for q in measured]

            shots = self.shots
            if shots:                                    # finite shots: evaluation only, no gradients
                diff = None
            node = qml.QNode(circuit, dev, interface="torch", diff_method=diff)
            if name == "qiskit.aer" and not shots:
                shots = AER_DEFAULT_SHOTS
            self._qnode = qml.set_shots(node, shots) if shots else node
        return self._qnode

    def expvals(self, z):
        """Measured <Z> of the measured qubits for a batch of features z (B, n) -> (B, K) float32.
        default.mixed holds a 4^n density matrix per image, so big batches are run in chunks of ~2^20 numbers."""
        if self.device_name == "default.mixed":
            z = torch.as_tensor(z, dtype=torch.float32)
            chunk = max(1, 2 ** 20 // 4 ** self.n)           # 6 qubits: 256 images, 8 qubits: 16 images
            if len(z) > chunk:
                return torch.cat([self._expvals(z[i:i + chunk]) for i in range(0, len(z), chunk)])
        return self._expvals(z)

    def _expvals(self, z):
        angles = feature_angles(z)
        weights = self.weights
        if self.device_name == "qiskit.aer":            # Aer runs NumPy circuits (no gradients)
            angles, weights = angles.detach().numpy(), weights.detach().numpy()
        elif self.shots:                                 # sampling needs probabilities that sum to 1 in float64
            angles, weights = angles.detach().double(), weights.detach().double()
        out = self.qnode()(angles, weights)
        out = [torch.as_tensor(o) for o in (out if isinstance(out, (list, tuple)) else [out])]
        if self.device_name in ("default.mixed", "qiskit.aer"):
            out = [o[..., 0] - o[..., 1] for o in out]   # <Z> = P(0) - P(1)
        ev = torch.stack(out, -1)
        if ev.ndim == 1:                                 # a single image comes back without the batch axis
            ev = ev[None, :]
        return ev.float()

    def head(self, ev):
        """Classical readout: measured <Z> values -> logits."""
        return self.scale * ev[:, 0] + self.bias if self.n_out == 1 else self.readout(ev)

    def forward(self, z):
        return self.head(self.expvals(z))

    def draw(self, z=None):
        """Text drawing of the circuit (PennyLane's qml.draw)."""
        z = torch.zeros(self.n) if z is None else torch.as_tensor(z, dtype=torch.float32)
        dev = qml.device("default.qubit", wires=self.n)
        node = qml.QNode(lambda a, w: (variational_circuit(a, w, self.entangler),
                                       [qml.expval(qml.PauliZ(q)) for q in self.measured])[1], dev)
        return qml.draw(node, decimals=2)(feature_angles(z).detach().numpy(), self.weights.detach().numpy())


def with_noise(model, p=0.0, shots=None, p1=None, readout=0.0, fold=1):
    """Copy of a trained VQC that runs at gate error p (p1 for one-qubit gates), readout error and shots;
    fold > 1 folds the circuit for zero-noise extrapolation."""
    twin = VQC(model.n, n_out=model.n_out, n_layers=model.n_layers, entangler=model.entangler, p=p, p1=p1,
               readout=readout, shots=shots, fold=fold)
    twin.load_state_dict(model.state_dict())
    return twin.eval()


def vqc_params(n, n_out, n_layers=N_LAYERS):
    return 2 * n_layers * n + (2 if n_out == 1 else n * n_out + n_out)


def matched_mlp_hidden(n_in, n_out, target):
    """Hidden width whose one-hidden-layer MLP parameter count is closest to `target`."""
    count = lambda h: n_in * h + h + h * n_out + n_out
    return min(range(1, 64), key=lambda h: abs(count(h) - target))
