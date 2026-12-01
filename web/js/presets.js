// Small teaching circuits for the Circuit Lab. Notes are shown in the "What's happening" panel.
const PI = Math.PI;
const RY = (q, theta) => ({ g: "RY", q: [q], theta });
const RZ = (q, theta) => ({ g: "RZ", q: [q], theta });

export const PRESETS = [
  {
    id: "superposition", name: "1 · Superposition", n: 1,
    blurb: "One qubit, one rotation: from |0⟩ to a fair coin.",
    columns: [
      { label: "RY(π/2)", gates: [RY(0, PI / 2)], note: {
        title: "RY(π/2): into superposition",
        body: "The arrow tips from the north pole (|0⟩) down to the equator. On the equator the qubit is <b>50% |0⟩ and 50% |1⟩</b> — a superposition. Measuring it is a fair coin flip.",
        terms: ["Superposition", "RY gate", "Bloch sphere"], watch: "Both histogram bars end at 50%." } },
    ],
  },
  {
    id: "phase", name: "2 · Phase & interference", n: 1,
    blurb: "RZ changes only phase — yet it changes the final answer.",
    columns: [
      { label: "RY(π/2)", gates: [RY(0, PI / 2)], note: {
        title: "RY(π/2): equal superposition", body: "Arrow to the equator: 50/50. Without the next two gates, another RY(π/2) would take it all the way to <b>|1⟩</b>.",
        terms: ["Superposition"] } },
      { label: "RZ(π/2)", gates: [RZ(0, PI / 2)], note: {
        title: "RZ(π/2): change the phase", body: "The arrow swings a quarter turn around the vertical axis. The odds of 0/1 are still exactly 50/50 — the histogram does not move. Only the <b>phase</b> changed.",
        terms: ["RZ gate", "Phase"], watch: "Height unchanged, direction around the equator changed." } },
      { label: "RZ(π/2)", gates: [RZ(0, PI / 2)], note: {
        title: "RZ(π/2) again", body: "Another quarter turn: the arrow now points to −x, the opposite side of the equator. Still 50/50.",
        terms: ["Phase"] } },
      { label: "RY(π/2)", gates: [RY(0, PI / 2)], note: {
        title: "The same RY(π/2) now gives |0⟩!", body: "Because the phase was flipped, the RY rotation now carries the arrow back <b>up to |0⟩</b> instead of down to |1⟩. The amplitudes cancel instead of adding: that's <b>interference</b>, and it is what makes phase useful.",
        terms: ["Interference", "Phase", "RY gate"], watch: "100% on |0⟩ — compare with what plain RY·RY would give." } },
    ],
  },
  {
    id: "cnot0", name: "3 · CNOT, control = 0", n: 2,
    blurb: "If the control is 0, nothing happens.",
    columns: [
      { label: "CNOT", gates: [{ g: "CNOT", q: [0, 1] }], note: {
        title: "CNOT with control |0⟩", body: "The control q0 is definitely 0, so the target q1 is <b>not</b> flipped. Nothing changes: still |00⟩, no entanglement.",
        terms: ["CNOT"] } },
    ],
  },
  {
    id: "cnot1", name: "4 · CNOT, control = 1", n: 2,
    blurb: "If the control is 1, the target flips. Still no entanglement.",
    columns: [
      { label: "X", gates: [{ g: "X", q: [0] }], note: {
        title: "X: flip q0 to |1⟩", body: "The X gate is the quantum NOT: q0's arrow rotates 180° from the north pole to the south pole.", terms: ["X gate"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [0, 1] }], note: {
        title: "CNOT with control |1⟩", body: "q0 is definitely 1, so q1 is definitely flipped: |10⟩ → |11⟩. Both arrows stay full length — the qubits are <b>not</b> entangled, because there was no superposition to correlate.",
        terms: ["CNOT"], watch: "No line appears in the entanglement web." } },
    ],
  },
  {
    id: "bell", name: "5 · Bell pair", n: 2,
    blurb: "Superposition + CNOT = entanglement.",
    columns: [
      { label: "H", gates: [{ g: "H", q: [0] }], note: {
        title: "Hadamard: q0 into superposition", body: "q0 becomes 50% |0⟩ + 50% |1⟩ (arrow to +x). q1 is still |0⟩.", terms: ["Hadamard (H)", "Superposition"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [0, 1] }], note: {
        title: "CNOT: the qubits become entangled", body: "In the branch where q0 is 1, q1 is flipped; where q0 is 0, it isn't. The result is the Bell state (|00⟩ + |11⟩)/√2. <b>Both arrows shrink to the centre</b>: neither qubit has a state of its own any more, yet they always agree — the web shows the maximum 2 bits of mutual information.",
        terms: ["Entanglement", "CNOT", "Mutual information"], watch: "Only |00⟩ and |11⟩ appear in the histogram and in the measured shots." } },
    ],
  },
  {
    id: "ghz", name: "6 · GHZ state", n: 3,
    blurb: "Three qubits that always agree.",
    columns: [
      { label: "H", gates: [{ g: "H", q: [0] }], note: { title: "Hadamard on q0", body: "q0 goes into an equal superposition.", terms: ["Hadamard (H)"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [0, 1] }], note: { title: "CNOT q0 → q1", body: "q0 and q1 become a Bell pair.", terms: ["Entanglement"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [1, 2] }], note: {
        title: "CNOT q1 → q2: three-way entanglement", body: "Now all three are linked: (|000⟩ + |111⟩)/√2. Every arrow is at the centre and every shot reads 000 or 111.",
        terms: ["Entanglement", "Measurement"] } },
    ],
  },
  {
    id: "mini", name: "7 · Mini classifier", n: 3,
    blurb: "Our circuit's recipe on 3 qubits: encode → rotate → CNOT ring.",
    columns: [
      { label: "Encode", gates: [RY(0, 0.9), RY(1, -0.6), RY(2, 0.3)], note: {
        title: "Encode 3 features", body: "Three made-up features become three RY angles (52°, −34°, 17°) — exactly how the real classifier encodes its 6 image features.", terms: ["Angle encoding"] } },
      { label: "RY", gates: [RY(0, 1.2), RY(1, -0.7), RY(2, 2.1)], note: { title: "Trainable RY", body: "Weights a training run would learn.", terms: ["Variational layer"] } },
      { label: "RZ", gates: [RZ(0, 0.8), RZ(1, -1.5), RZ(2, 0.4)], note: { title: "Trainable RZ", body: "Phase rotations: the histogram stays the same.", terms: ["RZ gate", "Phase"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [0, 1] }], note: { title: "Ring CNOT q0 → q1", body: "First link of the entangling ring.", terms: ["CNOT"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [1, 2] }], note: { title: "Ring CNOT q1 → q2", body: "Second link.", terms: ["CNOT"] } },
      { label: "CNOT", gates: [{ g: "CNOT", q: [2, 0] }], note: { title: "Ring CNOT q2 → q0", body: "The ring closes: every qubit is now connected to every other one, so every feature can influence the qubit we measure.", terms: ["Entanglement"] } },
    ],
  },
  {
    id: "cz", name: "8 · CZ gate", n: 2,
    blurb: "CZ only flips a phase, so it needs an H to show up. CZ = CNOT with an H on the target.",
    columns: [
      { label: "H, H", gates: [{ g: "H", q: [0] }, { g: "H", q: [1] }], note: {
        title: "Hadamard on both qubits", body: "Both arrows go to +x: each qubit is 50% |0⟩ and 50% |1⟩, so all four outcomes 00, 01, 10, 11 are equally likely.",
        terms: ["Hadamard (H)", "Superposition"] } },
      { label: "CZ", gates: [{ g: "CZ", q: [0, 1] }], note: {
        title: "CZ: a phase flip, no change in the odds", body: "CZ flips the sign of the |11⟩ part and does nothing else. The histogram does <b>not</b> move, but the qubits are now <b>entangled</b>: both arrows shrink to the centre. The entanglement is hidden in the phase.",
        terms: ["CZ", "Phase", "Entanglement"], watch: "The histogram stays flat, yet the entanglement web lights up." } },
      { label: "H", gates: [{ g: "H", q: [1] }], note: {
        title: "H on q1 reveals it", body: "A Hadamard on q1 turns the hidden phase into a visible difference. Together, CZ with H on both sides of the target <b>is</b> a CNOT, so the result is the Bell pair (|00⟩ + |11⟩)/√2: only 00 and 11 appear.",
        terms: ["Entanglement", "CZ", "CNOT"], watch: "Only |00⟩ and |11⟩ remain, the same result as the CNOT Bell pair." } },
    ],
  },
  {
    id: "mini_cz", name: "9 · Mini classifier, CZ ring", n: 3,
    blurb: "The same recipe as 7, with a CZ ring. Compare which qubits it can influence.",
    columns: [
      { label: "Encode", gates: [RY(0, 0.9), RY(1, -0.6), RY(2, 0.3)], note: {
        title: "Encode 3 features", body: "The same three made-up features as in preset 7, loaded as RY angles.", terms: ["Angle encoding"] } },
      { label: "RY", gates: [RY(0, 1.2), RY(1, -0.7), RY(2, 2.1)], note: { title: "Trainable RY", body: "Weights a training run would learn.", terms: ["Variational layer"] } },
      { label: "RZ", gates: [RZ(0, 0.8), RZ(1, -1.5), RZ(2, 0.4)], note: { title: "Trainable RZ", body: "Phase rotations: the histogram stays the same.", terms: ["RZ gate", "Phase"] } },
      { label: "CZ", gates: [{ g: "CZ", q: [0, 1] }], note: { title: "Ring CZ q0 — q1", body: "First link of the ring. CZ is symmetric: it has no control and no target.", terms: ["CZ"] } },
      { label: "CZ", gates: [{ g: "CZ", q: [1, 2] }], note: { title: "Ring CZ q1 — q2", body: "Second link.", terms: ["CZ"] } },
      { label: "CZ", gates: [{ g: "CZ", q: [2, 0] }], note: {
        title: "Ring CZ q2 — q0", body: "The ring closes. Because CZ only changes phases, it never changes the odds of 0 and 1, so <b>the histogram is the same as it was after the RZ step</b>. Compare with preset 7, where the CNOT ring changes it. This is why a CZ-ring circuit reads only a few nearby qubits and is more robust to noise (report §5.10).",
        terms: ["CZ", "Entanglement"], watch: "The histogram does not change at all across the three CZ gates." } },
    ],
  },
];
