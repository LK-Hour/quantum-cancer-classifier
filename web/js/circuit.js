// Quantum circuit diagram (SVG) with a moving playhead.
import { s, css, deg, qColor } from "./util.js";

const COL_W = 60, LEFT = 86, TOP = 40, ROW_H = 52, RIGHT = 28;
const GATE_COLOR = { RY: "--g-ry", RZ: "--g-rz", H: "--g-h", X: "--g-x" };

export function gateText(g) {
  if (g.g === "CNOT") return `CNOT: control q${g.q[0]} → target q${g.q[1]}`;
  if (g.g === "CZ") return `CZ between q${g.q[0]} and q${g.q[1]}`;
  if (g.theta != null) return `${g.g}(${g.theta.toFixed(3)} rad = ${deg(g.theta)}) on q${g.q[0]}${g.role === "data" ? " — encodes a feature" : g.role === "weight" ? " — trainable weight" : ""}`;
  return `${g.g} on q${g.q[0]}`;
}

function groupsOf(columns) {
  const out = [];
  columns.forEach((c, i) => {
    const name = c.layer != null ? (c.layer === 0 ? "Encode" : `Layer ${c.layer}`) : null;
    if (!name) return;
    const last = out[out.length - 1];
    if (last && last.name === name) last.end = i; else out.push({ name, start: i, end: i });
  });
  return out;
}

export function renderCircuit(container, trace, onSelect) {
  const n = trace.n, cols = trace.columns, C = cols.length;
  const measured = trace.measured || [...Array(n).keys()];
  const W = LEFT + (C + 1) * COL_W + RIGHT, H = TOP + n * ROW_H + 8;
  const wy = (q) => TOP + q * ROW_H + ROW_H / 2;
  const cx = (i) => LEFT + i * COL_W + COL_W / 2;

  const svg = s("svg", { class: "circuit", width: W, height: H, viewBox: `0 0 ${W} ${H}` });

  // group brackets / per-column labels
  const groups = groupsOf(cols);
  if (groups.length) {
    for (const g of [...groups, { name: "Measure", start: C, end: C }]) {
      const x0 = cx(g.start) - COL_W / 2 + 6, x1 = cx(g.end) + COL_W / 2 - 6;
      svg.append(s("path", { class: "group-bracket", d: `M${x0} ${TOP - 6} v-5 H${x1} v5` }));
      svg.append(s("text", { class: "group-label", x: (x0 + x1) / 2, y: TOP - 17, "text-anchor": "middle", text: g.name }));
    }
  } else {
    cols.forEach((c, i) => svg.append(s("text", { class: "group-label", x: cx(i), y: TOP - 12, "text-anchor": "middle", text: c.label || "" })));
    svg.append(s("text", { class: "group-label", x: cx(C), y: TOP - 12, "text-anchor": "middle", text: "Measure" }));
  }

  // wires
  for (let q = 0; q < n; q++) {
    svg.append(s("line", { class: "wire", x1: LEFT - 8, x2: cx(C) + 16, y1: wy(q), y2: wy(q) }));
    svg.append(s("circle", { cx: 10, cy: wy(q), r: 5, fill: qColor(q) }));
    svg.append(s("text", { class: "wire-label", x: 20, y: wy(q) + 4, text: `q${q} |0⟩` }));
  }

  const colEls = [];
  cols.forEach((col, i) => {
    const g = s("g", { class: "col", "data-i": i });
    g.append(s("rect", { class: "hit", x: cx(i) - COL_W / 2 + 3, y: TOP - 2, width: COL_W - 6, height: n * ROW_H + 4, rx: 10 }));
    const title = s("title", { text: `Step ${i + 1}: ${col.label || ""}\n` + col.gates.map(gateText).join("\n") });
    g.append(title);
    for (const gate of col.gates) {
      const x = cx(i);
      if (gate.g === "CNOT" || gate.g === "CZ") {
        const [c, t] = gate.q;
        g.append(s("line", { class: "ctrl-line", x1: x, x2: x, y1: wy(c), y2: wy(t) }));
        g.append(s("circle", { class: "ctrl", cx: x, cy: wy(c), r: 5.5 }));
        if (gate.g === "CNOT") {
          g.append(s("circle", { class: "target", cx: x, cy: wy(t), r: 12, fill: css("--surface-solid") }));
          g.append(s("line", { class: "ctrl-line", x1: x - 12, x2: x + 12, y1: wy(t), y2: wy(t) }));
          g.append(s("line", { class: "ctrl-line", x1: x, x2: x, y1: wy(t) - 12, y2: wy(t) + 12 }));
        } else {
          g.append(s("circle", { class: "ctrl", cx: x, cy: wy(t), r: 5.5 }));
        }
      } else {
        const q = gate.q[0], y = wy(q);
        const hasArg = gate.theta != null;
        g.append(s("rect", { class: "gate-box", x: x - 22, y: y - 17, width: 44, height: 34, rx: 8, fill: css(GATE_COLOR[gate.g] || "--g-ry") }));
        g.append(s("text", { class: "gate-name", x, y: hasArg ? y - 2 : y + 4, text: gate.g }));
        if (hasArg) g.append(s("text", { class: "gate-arg", x, y: y + 10, text: deg(gate.theta) }));
      }
    }
    g.addEventListener("click", () => onSelect(i + 1));
    svg.append(g);
    colEls.push(g);
  });

  // measurement column
  const mg = s("g", { class: "col", "data-i": C });
  mg.append(s("rect", { class: "hit", x: cx(C) - COL_W / 2 + 3, y: TOP - 2, width: COL_W - 6, height: n * ROW_H + 4, rx: 10 }));
  mg.append(s("title", { text: `Measure ${measured.map((q) => "q" + q).join(", ")} in the Z basis` }));
  for (const q of measured) {
    const x = cx(C), y = wy(q);
    mg.append(s("rect", { class: "meter-box", x: x - 18, y: y - 15, width: 36, height: 30, rx: 7 }));
    mg.append(s("path", { class: "meter", d: `M${x - 10} ${y + 6} A 11 11 0 0 1 ${x + 10} ${y + 6}` }));
    mg.append(s("line", { class: "meter", x1: x, y1: y + 7, x2: x + 7, y2: y - 7 }));
  }
  mg.addEventListener("click", () => onSelect(C + 1));
  svg.append(mg);
  colEls.push(mg);

  const playhead = s("line", { class: "playhead", x1: 0, x2: 0, y1: TOP - 4, y2: TOP + n * ROW_H + 4 });
  svg.append(playhead);

  container.innerHTML = "";
  container.append(svg);

  return {
    setStep(step) {
      colEls.forEach((el, i) => {
        el.classList.toggle("future", i >= step);
        el.classList.toggle("current", i === step - 1);
      });
      const x = step === 0 ? LEFT - 6 : cx(step - 1) + COL_W / 2;
      playhead.style.transform = `translateX(${x}px)`;
      const target = x - container.clientWidth / 2;
      if (container.scrollWidth > container.clientWidth) container.scrollTo({ left: Math.max(0, target), behavior: "smooth" });
    },
  };
}
