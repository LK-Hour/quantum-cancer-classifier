// Plain-language explanation of every step, computed from the simulated state.
import { deg, pct } from "./util.js";

export const TERMS = {
  "Qubit": "A quantum bit. Like a bit it can be read as 0 or 1, but before it is read it can be in a mix (superposition) of both.",
  "Bloch sphere": "A globe that pictures one qubit. North pole = |0⟩, south pole = |1⟩, anything else = superposition. The arrow's height gives the odds of reading 0 or 1.",
  "Basis state": "One definite bitstring such as |000000⟩. With n qubits there are 2ⁿ of them (64 for 6 qubits, 4,096 for 12), one bar each in the histogram.",
  "Superposition": "A qubit that is partly |0⟩ and partly |1⟩ at once. Its arrow points somewhere between the poles. Reading it gives 0 or 1 at random.",
  "Angle encoding": "Putting data into a circuit as rotation angles: one feature → one RY rotation on one qubit. Here θ = (π/2)*tanh(z).",
  "RY gate": "Rotates the qubit's arrow around the Y axis. This changes the probability of reading 0 vs 1.",
  "RZ gate": "Rotates the arrow around the vertical Z axis. It changes only the phase — the odds of 0/1 stay the same.",
  "Phase": "The 'direction around the equator' of a qubit. Invisible to a single measurement, but it changes what later gates do (interference).",
  "Variational layer": "A block of gates whose angles are trainable weights. Training adjusts them, the same way a neural network adjusts its weights.",
  "CZ": "Controlled-Z: a two-qubit gate that flips the sign (phase) of the |11⟩ part. It never changes the odds of 0 and 1 by itself, but it entangles the qubits. A CNOT is a CZ with a Hadamard on each side of the target.",
  "CNOT": "Controlled-NOT: a two-qubit gate that flips the target qubit only if the control qubit is 1. The main tool for creating entanglement.",
  "Entanglement": "When qubits share one joint state that can't be split into separate states for each qubit. Each qubit's own arrow shrinks toward the centre.",
  "Mutual information": "How much knowing one qubit tells you about another (0–2 bits). It grows when CNOTs correlate them.",
  "Measurement": "Reading a qubit. The superposition collapses to 0 or 1 at random, with the odds given by the state.",
  "Shots": "How many times the circuit is run and measured. More shots → a more precise estimate of the average.",
  "Expectation value ⟨Z⟩": "The average of +1 (read 0) and −1 (read 1) over many shots: ⟨Z⟩ = P(0) − P(1). It is the number the classifier uses.",
  "Readout": "The small classical step after measurement that turns ⟨Z⟩ values into class probabilities.",
  "Readout error": "A measurement mistake: the qubit was 0 but the hardware reports 1 (or the reverse). Typically 0.1–4% on today's devices. It shrinks ⟨Z⟩ by a factor (1 − 2*error).",
  "Noise-aware training": "Training the circuit on a simulator that already includes gate noise, so the learned weights expect it and the readout is calibrated for the shrunken ⟨Z⟩ values.",
  "Error mitigation (QEM)": "Classical tricks that estimate the noise-free result from extra circuit runs, without extra qubits. It reduces the bias noise causes, but costs more shots and adds variance. This app offers readout-error mitigation and zero-noise extrapolation.",
  "Readout-error mitigation": "Measure calibration circuits (|0…0⟩ and |1…1⟩) to learn how often each qubit's 0 and 1 are misread, then invert that 2×2 confusion matrix to correct the measured ⟨Z⟩.",
  "Zero-noise extrapolation (ZNE)": "Run the circuit at several amplified noise levels (λ = 1, 3, 5), fit a curve through the results and read it at λ = 0. The approach of the Mitiq library used in the course lab.",
  "Gate folding": "How ZNE amplifies noise: replace a gate G by GG†G. The ideal result is unchanged (G†G = identity), but there are 3× as many noisy gates.",
  "Error correction (QEC)": "Encoding one logical qubit in many physical qubits so errors can be detected and fixed during the computation. Needs far more qubits than these 6-12 qubit circuits have, which is why near-term devices use mitigation instead.",
  "Depolarizing noise": "A hardware error model: with probability p a qubit's state is replaced by random noise. It shrinks arrows and pushes ⟨Z⟩ toward 0.",
  "Mixed state": "A state that is uncertain, either because of noise or because the qubit is entangled with others. Shown as an arrow shorter than 1.",
  "Hadamard (H)": "A gate that turns |0⟩ into an equal superposition of |0⟩ and |1⟩ (arrow to +x on the equator).",
  "X gate": "The quantum NOT: flips |0⟩ ↔ |1⟩ (rotates the arrow by 180° around the X axis).",
  "Interference": "Amplitudes can add up or cancel. Phase decides which, so changing phase can change the final outcome.",
};

const len = (v) => Math.hypot(v[0], v[1], v[2]);
const p1 = (b) => (1 - b[2]) / 2;
const mi = (snap, a, b) => {
  const l = snap.links.find((x) => (x[0] === a && x[1] === b) || (x[0] === b && x[1] === a));
  return l ? l[2] : 0;
};

function noiseNote(ctx, snap, trace) {
  if (!ctx.noise || !snap) return "";
  if (trace && trace.simulator && !trace.simulator.noisy_states) {
    return `<p><b>Noise (${ctx.noise}% gate error):</b> with ${trace.n} qubits an exact noisy state needs 4<sup>${trace.n}</sup> numbers per step,
      so these steps show the noise-free state. The measured shots at the end do include the gate noise (sampled on Qiskit Aer).</p>`;
  }
  return `<p><b>Noise (${ctx.noise}% gate error):</b> the whole register's purity is now <b>${snap.purity.toFixed(3)}</b> (1 = perfect).
    Some of the arrow shrinkage you see is noise, not entanglement.</p>`;
}

export function explainStep(trace, step, ctx) {
  const C = trace.columns.length;
  const snap = trace.steps[Math.min(step, C)];
  const prev = step > 0 ? trace.steps[Math.min(step - 1, C)] : null;
  const n = trace.n;

  if (step === 0) {
    return {
      kicker: "Step 0: initial state",
      title: `All ${n > 1 ? n + " qubits start" : "qubits start"} in |0⟩`,
      body: `<p>Every arrow points to the north pole, so each qubit is definitely <b>0</b>.
        The register is in the single basis state |${"0".repeat(n)}⟩ — the histogram has 100% on one bar.</p>`,
      terms: ["Qubit", "Bloch sphere", "Basis state"],
      watch: "Press play (or →) to apply the first column of gates.",
    };
  }

  if (step === C + 1) {
    const m = trace.measurement;
    const measured = trace.measured || [...Array(n).keys()];
    const which = measured.length === n ? "every qubit" : measured.map((q) => "q" + q).join(", ");
    const body = m.shots
      ? `<p>We measure ${which}. Each <b>shot</b> runs the whole circuit once and reads a random bitstring — the superposition collapses.
         Repeating it <b>${m.shots.toLocaleString()}</b> times and averaging gives ⟨Z⟩ = P(0) − P(1) for each measured qubit.</p>
         <p>With finite shots the estimate wobbles by about ±${(1 / Math.sqrt(m.shots)).toFixed(3)} — that's <b>shot noise</b>.</p>` +
        (m.readout ? `<p><b>Readout error ${+(m.readout * 100).toFixed(2)}%:</b> ${m.flipped_bits.toLocaleString()} of the ${(m.shots * n).toLocaleString()} measured bits were reported wrongly.</p>` : "")
      : `<p>Exact mode (infinite shots): ⟨Z⟩ for ${which} is taken straight from the simulation, with no sampling error.</p>`;
    return {
      kicker: `Step ${C + 1}: measurement`,
      title: m.shots ? `Measure ${m.shots.toLocaleString()} shots` : "Measure (exact)",
      body: body + (ctx.kind === "model" ? `<p>The measured ⟨Z⟩ ${measured.length > 1 ? "values go" : "goes"} through a tiny classical readout to become the prediction (right panel below).</p>` : ""),
      terms: ["Measurement", "Shots", "Expectation value ⟨Z⟩", m.readout ? "Readout error" : null, ctx.kind === "model" ? "Readout" : null].filter(Boolean),
      watch: "Watch the shots stream in and the bars converge to the exact probabilities (black tick).",
    };
  }

  const col = trace.columns[step - 1];
  const extra = noiseNote(ctx, snap, trace);

  if (col.note) {
    return { kicker: `Step ${step}`, title: col.note.title, body: `<p>${col.note.body}</p>` + extra, terms: col.note.terms || [], watch: col.note.watch };
  }

  const g0 = col.gates[0];
  if (col.kind === "encode") {
    const z = ctx.z || [];
    const list = col.gates.map((g) => `<span>q${g.q[0]}: ${z.length ? `z=${z[g.q[0]].toFixed(2)} → ` : ""}${deg(g.theta)}</span>`).join("");
    return {
      kicker: `Step ${step}: encoding`,
      title: "Angle encoding: features become rotations",
      body: `<p>Each image feature zᵢ is squashed by tanh and turned into an angle <b>θᵢ = (π/2)*tanh(zᵢ)</b>. RY(θ) tilts that qubit's arrow
        away from |0⟩: a positive feature tilts toward +x, a negative one toward −x, and a bigger feature tilts further.</p>
        <div class="angle-list">${list}</div>
        <p>The qubits are now in <b>superposition</b>, but still independent of each other — no lines in the entanglement web yet.</p>` + extra,
      terms: ["Angle encoding", "RY gate", "Superposition"],
      watch: "The histogram spreads from one bar to many bitstrings.",
    };
  }

  if (col.kind === "rotate" && g0.g === "RY") {
    return {
      kicker: `Step ${step}: layer ${col.layer}, trainable`,
      title: "Trainable RY rotations",
      body: `<p>These ${col.gates.length} angles are <b>learned weights</b>: training found them by gradient descent, just like weights in a neural network.
        RY turns each arrow around the Y axis, which changes how likely each qubit is to read 0 or 1.</p>` + extra,
      terms: ["Variational layer", "RY gate"],
      watch: "Each arrow swings around the glowing Y axis.",
    };
  }

  if (col.kind === "rotate" && g0.g === "RZ") {
    const last = col.layer === Math.max(...trace.columns.map((c) => c.layer || 0));
    return {
      kicker: `Step ${step}: layer ${col.layer}, trainable`,
      title: "Trainable RZ rotations (phase)",
      body: `<p>RZ spins each arrow around the vertical Z axis. That changes the qubit's <b>phase</b> but not its odds of reading 0 or 1 —
        notice the histogram does not move.</p>
        <p>${last
          ? `Fun fact: in the <b>last</b> layer only ${trace.ring || "entangling"} gates follow, and they just ${trace.ring === "CZ" ? "change signs" : "shuffle bitstrings"}, so this RZ cannot change the final prediction at all.`
          : "Phase matters later: the next layer's RY rotations mix amplitudes again, and the phase decides whether they add up or cancel (interference)."}</p>` + extra,
      terms: ["RZ gate", "Phase", "Interference"],
      watch: "Arrows circle around the vertical axis; their height stays the same.",
    };
  }

  if (g0.g === "CNOT" || g0.g === "CZ") {
    const [c, t] = g0.q;
    const pc = p1(prev.bloch[c]);
    const dmi = mi(snap, c, t) - mi(prev, c, t);
    const dEnt = snap.entropy[c] + snap.entropy[t] - prev.entropy[c] - prev.entropy[t];
    let effect;
    if (pc < 0.03 || pc > 0.97) {
      effect = `<p>Because q${c} is almost certainly <b>${pc < 0.5 ? "0" : "1"}</b>, this ${g0.g} acts like ${pc < 0.5 ? "“do nothing”" : g0.g === "CNOT" ? "“always flip”" : "“always a Z on the other qubit”"}, so it creates almost no entanglement.</p>`;
    } else if (dmi > 0.04 || dEnt > 0.04) {
      effect = `<p>That creates <b>entanglement</b>: the q${c}–q${t} line in the web is now <b>${mi(snap, c, t).toFixed(2)} bits</b>
        (was ${mi(prev, c, t).toFixed(2)}), and their arrows shrink to |r| = ${len(snap.bloch[c]).toFixed(2)} and ${len(snap.bloch[t]).toFixed(2)}.
        An entangled qubit has no definite direction of its own — part of its information now lives in the correlation.</p>`;
    } else {
      effect = `<p>Here the change in entanglement is small (${dmi >= 0 ? "+" : ""}${dmi.toFixed(2)} bits): the qubits were already correlated, or the
        ${g0.g} moved correlations around rather than creating new ones.</p>`;
    }
    return {
      kicker: `Step ${step}: layer ${col.layer}, entangling`,
      title: g0.g === "CNOT" ? `CNOT q${c} → q${t}` : `CZ q${c} — q${t}`,
      body: (g0.g === "CNOT"
        ? `<p>A CNOT flips the <b>target</b> q${t} only when the <b>control</b> q${c} is 1. Right now q${c} is 1 with probability <b>${pct(pc)}</b>,
           so the target is flipped in some branches of the superposition and not in others.</p>`
        : `<p>A CZ flips the sign (phase) of the |11⟩ part of q${c} and q${t}. It is symmetric (no control or target) and never changes
           the histogram by itself, but the phase it writes turns into entanglement that later rotations make visible.</p>`) + effect + extra,
      terms: [g0.g === "CZ" && TERMS.CZ ? "CZ" : "CNOT", "Entanglement", "Mutual information"],
      watch: `Watch the q${c}–q${t} line in the entanglement web and the length of both arrows.`,
    };
  }

  return { kicker: `Step ${step}`, title: col.label || "Gate", body: `<p>${col.gates.map((g) => g.g).join(", ")}</p>` + extra, terms: [] };
}
