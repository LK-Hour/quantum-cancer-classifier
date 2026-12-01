"""Draw the variational circuits of the qubit-scaling study (6, 8, 10, 12 qubits; CNOT and CZ ring).

The structure follows qcancer/quantum_circuits.py (variational_circuit, PennyLane), and every figure is checked against the
PennyLane circuit before it is drawn (check_against_pennylane):
  encoding   RY(theta_i) on qubit i, theta_i = (pi/2) tanh(z_i), z_i = i-th whitened PCA feature
  layer l    RY(w_{l,i}) then RZ(phi_{l,i}) on every qubit, then the ring CNOT/CZ(i -> i+1 mod n), i = 0..n-1
  readout    <Z_0> (2 classes) or <Z_0> ... <Z_{n-1}> (9 classes)

    uv run python docs/figures/make_circuits.py        # writes circuit_XXq_{cnot,cz}.png next to this file
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Arc, Circle, FancyBboxPatch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))             # project root, so `qcancer` imports
N_LAYERS = 2
QUBITS = [6, 8, 10, 12]

# ---------------------------------------------------------------- style
FONT = next((f for f in ["Noto Sans", "Adwaita Sans", "Liberation Sans", "DejaVu Sans"]
             if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": FONT,
                     "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
                     "mathtext.fallback": "stixsans"})

INK, MUTED, FAINT = "#1c2333", "#5b6474", "#9aa3b2"
WIRE = "#b6bdc9"
STAGE = {  # (gate fill, panel tint, title colour)
    "enc": ("#4263eb", "#eef2ff", "#364fc7"),
    "var": ("#0ca678", "#e9f8f2", "#087f5b"),
    "ent": ("#7048e8", None, "#5f3dc4"),
    "meas": ("#f08c00", "#fff6e6", "#d9480f"),
}
BOX_H = 0.62


def rbox(ax, x, y, w, h, fc, ec="none", lw=0, r=0.12, z=3, alpha=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, ls=ls))


def gate(ax, x, y, w, label, fill, fs):
    rbox(ax, x, y, w, BOX_H, fill, z=3)
    ax.text(x, y - 0.01, label, ha="center", va="center", fontsize=fs, color="white", zorder=4)


def meter(ax, x, y, strong, fs):
    fill = STAGE["meas"][0]
    if strong:
        rbox(ax, x, y, 0.78, BOX_H, fill, z=3)
        col = "white"
    else:
        rbox(ax, x, y, 0.78, BOX_H, "white", ec=fill, lw=1.1, z=3, ls=(0, (3, 2)), alpha=0.9)
        col = fill
    ax.add_patch(Arc((x, y - 0.13), 0.46, 0.42, theta1=0, theta2=180, color=col, lw=1.4, zorder=4))
    ax.plot([x, x + 0.16], [y - 0.13, y + 0.17], color=col, lw=1.4, zorder=4, solid_capstyle="round")
    ax.add_patch(Circle((x, y - 0.13), 0.035, color=col, zorder=4))


def two_qubit(ax, x, yc, yt, kind):
    col = STAGE["ent"][0]
    ax.plot([x, x], [yc, yt], color=col, lw=1.8, zorder=2, solid_capstyle="round")
    ax.add_patch(Circle((x, yc), 0.1, color=col, zorder=4))
    if kind == "CNOT":
        ax.add_patch(Circle((x, yt), 0.21, fc="white", ec=col, lw=1.8, zorder=4))
        ax.plot([x - 0.21, x + 0.21], [yt, yt], color=col, lw=1.8, zorder=5)
        ax.plot([x, x], [yt - 0.21, yt + 0.21], color=col, lw=1.8, zorder=5)
    else:
        ax.add_patch(Circle((x, yt), 0.1, color=col, zorder=4))


def check_against_pennylane(n, kind):
    """Build the real circuit with PennyLane and compare it, wire by wire, with what draw() shows.

    Drawn: RY(encoding) on every qubit; per layer RY then RZ on every qubit, then the ring gate (q -> q+1 mod n) for
    q = 0..n-1. Gates on different wires commute, so the order inside one column does not matter, but the order on each
    wire and the ring pairs must match."""
    import pennylane as qml
    import torch
    from qcancer.quantum_circuits import variational_circuit

    angles, weights = torch.zeros(n), torch.zeros(N_LAYERS, n, 2)
    with qml.queuing.AnnotatedQueue() as q:
        variational_circuit(angles, weights, entangler=kind)
    ops = qml.tape.QuantumScript.from_queue(q).operations

    expected = []                                         # (gate name, wires), in drawn order
    expected += [("RY", (i,)) for i in range(n)]
    for _ in range(N_LAYERS):
        expected += [("RY", (i,)) for i in range(n)] + [("RZ", (i,)) for i in range(n)]
        expected += [(kind, (c, (c + 1) % n)) for c in range(n)]

    def per_wire(seq):
        out = {w: [] for w in range(n)}
        for name, wires in seq:
            for w in wires:
                out[w].append((name, wires))
        return out

    actual = [(op.name, tuple(op.wires)) for op in ops]
    assert per_wire(actual) == per_wire(expected), f"drawn circuit differs from the PennyLane circuit ({n} qubits, {kind})"
    assert len(actual) == len(expected)
    return len(actual)


def draw(n, kind):
    n_gates = check_against_pennylane(n, kind)
    print(f"  {n} qubits, {kind}: drawn circuit matches the PennyLane circuit ({n_gates} gates)")
    fs = 10 if n <= 8 else 9.5
    y = lambda q: -1.0 * q                                  # qubit 0 on top
    wide = 0.3 if n >= 10 else 0.0                          # two-digit indices need wider boxes
    w_enc, w_var, w_ent, w_meas, gap = 1.3 + wide, 1.6 + wide, 0.6, 0.95, 0.16

    # ---- column layout: x centre of every column, grouped by stage
    cols, x = [], 0.0
    def add(kind_, arg, w):
        nonlocal x
        x += w / 2
        cols.append((kind_, arg, x))
        x += w / 2 + gap
    stages = []
    x0 = x; add("enc", None, w_enc); stages.append(("enc", ("Encode", "angles"), x0, x - gap)); x += 0.35
    for l in range(N_LAYERS):
        x0 = x
        add("ry", l, w_var); add("rz", l, w_var)
        for c in range(n):
            add("ent", (l, c), w_ent)
        stages.append(("var", (f"Layer {l + 1}", f"trainable rotations + {kind} ring"), x0, x - gap)); x += 0.35
    x0 = x; add("meas", None, w_meas); stages.append(("meas", ("Measure", r"$\langle Z \rangle$"), x0, x - gap))
    x_end = x

    x_label = -2.35 - (0.45 if n >= 10 else 0.0)                                         # left margin for qubit labels
    fig_w, fig_h = 0.46 * (x_end - x_label + 0.6), 0.52 * (n + 3.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(x_label - 0.1, x_end + 0.5)
    ax.set_ylim(y(n - 1) - 1.45, 1.5)
    ax.axis("off")

    # ---- stage panels and titles
    top, bot = 0.62, y(n - 1) - 0.62
    for i, (key, title, a, b) in enumerate(stages):
        tint, tcol = STAGE[key][1], STAGE[key][2]
        rbox(ax, (a + b) / 2, (top + bot) / 2, b - a + 0.3, top - bot, tint, r=0.25, z=0)
        ax.text((a + b) / 2, top + 0.52, f"{i + 1} · {title[0]}", ha="center", va="bottom", fontsize=fs,
                color=tcol, fontweight="bold")
        ax.text((a + b) / 2, top + 0.2, title[1], ha="center", va="bottom", fontsize=fs - 1.5, color=tcol)

    # ---- wires and labels
    for q in range(n):
        ax.plot([-0.55, x_end - gap + 0.1], [y(q), y(q)], color=WIRE, lw=1.3, zorder=1, solid_capstyle="round")
        ax.text(-0.62, y(q), r"$|0\rangle$", ha="right", va="center", fontsize=fs, color=MUTED)
        ax.text(x_label, y(q) + 0.12, f"q{q}", ha="left", va="center", fontsize=fs + 0.5, color=INK,
                fontweight="bold")
        ax.text(x_label, y(q) - 0.2, rf"$z_{{{q}}}$ · PC{q + 1}", ha="left", va="center", fontsize=fs - 2,
                color=FAINT)

    # ---- gates
    for kind_, arg, cx in cols:
        if kind_ == "ent":
            l, c = arg
            two_qubit(ax, cx, y(c), y((c + 1) % n), kind)
            continue
        for q in range(n):
            if kind_ == "enc":
                gate(ax, cx, y(q), w_enc, rf"$R_Y(\theta_{{{q}}})$", STAGE["enc"][0], fs)
            elif kind_ == "ry":
                gate(ax, cx, y(q), w_var, rf"$R_Y(w_{{{arg + 1},{q}}})$", STAGE["var"][0], fs)
            elif kind_ == "rz":
                gate(ax, cx, y(q), w_var, rf"$R_Z(\varphi_{{{arg + 1},{q}}})$", STAGE["var"][0], fs)
            elif kind_ == "meas":
                meter(ax, cx, y(q), strong=(q == 0), fs=fs)

    # ---- title, subtitle, footer
    p2, p9 = 2 * N_LAYERS * n + 2, 2 * N_LAYERS * n + 9 * n + 9
    fig.text(0.012, 0.985, f"{n}-qubit variational quantum classifier  ·  {kind} ring", ha="left", va="top",
             fontsize=fs + 6, color=INK, fontweight="bold")
    fig.text(0.012, 0.985 - 0.3 / fig_h, f"{N_LAYERS} layers   ·   {N_LAYERS * n} {kind} gates   ·   "
             f"{2 * N_LAYERS * n} trainable rotation angles   ·   {p2} parameters (breast, 2 classes)   ·   "
             f"{p9} parameters (PathMNIST, 9 classes)", ha="left", va="top", fontsize=fs, color=MUTED)
    foot_y = y(n - 1) - 1.05
    ax.text(x_label, foot_y, r"$\theta_i = \frac{\pi}{2}\,\tanh(z_i)$", ha="left", va="center", fontsize=fs + 1,
            color=STAGE["enc"][2])
    ax.text(x_label + 3.4 + (0.45 if n >= 10 else 0.0), foot_y,
            r"Solid meter: read in both tasks, p(malignant) = $\sigma(a\,\langle Z_0\rangle + b)$.   "
            rf"Dashed meters: read only in the 9-class task, $\langle Z_0\rangle \ldots \langle Z_{{{n - 1}}}\rangle$"
            rf" $\rightarrow$ linear ({n} $\rightarrow$ 9) $\rightarrow$ softmax.",
            ha="left", va="center", fontsize=fs - 0.5, color=MUTED)

    path = OUT / f"circuit_{n:02d}q_{kind.lower()}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("font:", FONT)
    for n in QUBITS:
        for kind in ("CNOT", "CZ"):
            print(draw(n, kind))
