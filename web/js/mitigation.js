// Quantum error mitigation: the per-image panel under the prediction cards, and the Results-page test-set study.
import { h, s, css, pct, fmtInt, attachTip } from "./util.js";
import { lineChart, legend } from "./charts.js";

export const MIT_LABEL = { none: "None", rem: "Readout-error mitigation", zne: "Zero-noise extrapolation", both: "Readout mitigation + ZNE" };
const f3 = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3);
const errPct = (v) => (v === 0 ? "0%" : `${+(v * 100).toFixed(v < 0.001 ? 3 : 2)}%`);

// ---------------------------------------------------------------- per-image panel
// r = /api/run response with r.mitigation; state.q = which measured qubit the ZNE plot shows
export function renderMitigationDetail(el, r, state = {}) {
  const m = r.mitigation;
  el.innerHTML = "";
  el.classList.toggle("hidden", !m);
  if (!m) return;
  const K = m.measured.length;
  const qi = Math.min(state.qi ?? 0, K - 1);
  const zne = m.scales.length > 1, rem = !!m.calibration;
  const shotsEach = m.shots_each ?? r.shots;
  const shotsTxt = shotsEach ? `${fmtInt(shotsEach)} shots each` : "exact expectation values";

  const head = h("div", { class: "mit-head" },
    h("b", {}, MIT_LABEL[m.method]),
    h("span", { class: "muted small" }, `${m.circuit_runs} circuit runs (${shotsTxt})${shotsEach ? ` = ${fmtInt(m.shots_total)} shots, vs ${fmtInt(shotsEach)} without mitigation` : ""}`));
  el.append(head);

  const steps = [];
  if (rem) {
    const e0 = avg(m.calibration.e0), e1 = avg(m.calibration.e1);
    steps.push(`<b>Calibrate:</b> prepare |0…0⟩ and |1…1⟩ and measure. Measured P(read 1 | was 0) = ${pct(e0, 2)}, P(read 0 | was 1) = ${pct(e1, 2)}
      (the second includes the X gate's own error). Each measured ⟨Z⟩ is corrected by inverting this 2×2 confusion matrix.`);
  }
  if (zne) {
    steps.push(`<b>Fold:</b> run the circuit at noise scale λ = 1, 3, 5 (every gate G → G·G†·G → G·G†·G·G†·G: same result, 3× / 5× the gate noise).`);
    steps.push(`<b>Extrapolate:</b> fit a parabola through the three ⟨Z⟩ values and read it at λ = 0 (Richardson weights ${m.weights.map((w) => (w >= 0 ? "+" : "−") + Math.abs(w)).join(", ")}).`);
  }
  el.append(h("ol", { class: "mit-steps" }, ...steps.map((t) => h("li", { html: t }))));

  const body = h("div", { class: "mit-body" });
  el.append(body);

  // table: rows = what was measured / corrected / extrapolated, columns = measured qubits
  const rows = [];
  m.scales.forEach((sc, i) => {
    rows.push([zne ? `Measured, λ = ${sc}` : "Measured", m.ez_raw[i]]);
    if (rem) rows.push([zne ? `Readout-corrected, λ = ${sc}` : "Readout-corrected", m.ez_corrected[i]]);
  });
  if (zne) rows.push(["Extrapolated to λ = 0", m.ez, "final"]);
  rows.push(["Noise-free circuit (target)", m.ez_ideal, "target"]);
  const tbl = h("table", { class: "data-table mit-table" },
    h("thead", {}, h("tr", {}, h("th", {}, "⟨Z⟩"), ...m.measured.map((q) => h("th", {}, `q${q}`)))),
    h("tbody", {}, ...rows.map(([name, vals, cls]) => h("tr", { class: cls || "" }, h("td", {}, name), ...vals.map((v) => h("td", {}, f3(v)))))));
  const errBefore = meanAbs(m.ez_raw[0], m.ez_ideal), errAfter = meanAbs(m.ez, m.ez_ideal);
  body.append(h("div", {}, h("div", { style: { overflowX: "auto" } }, tbl),
    h("p", { class: "hint", style: { marginTop: "8px" } },
      `Mean |⟨Z⟩ − target|: ${errBefore.toFixed(3)} unmitigated → ${errAfter.toFixed(3)} mitigated` +
      (errAfter > errBefore ? " (worse: with finite shots the correction amplifies sampling noise)." : "."))));

  if (zne) {
    const plotBox = h("div", { class: "zne-plot" });
    if (K > 1) {
      const sw = h("div", { class: "segmented small" }, ...m.measured.map((q, i) =>
        h("button", { class: i === qi ? "active" : "", onclick: () => { state.qi = i; renderMitigationDetail(el, r, state); } }, `q${q}`)));
      plotBox.append(sw);
    }
    plotBox.append(znePlot(m, qi, rem));
    body.append(plotBox);
  }
}

const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const meanAbs = (a, b) => avg(a.map((v, i) => Math.abs(v - b[i])));

function znePlot(m, qi, rem) {
  const W = 300, H = 190, mg = { l: 44, r: 12, t: 12, b: 34 };
  const pts = m.scales.map((sc, i) => [sc, m.ez_corrected[i][qi]]);
  const final = m.ez[qi], target = m.ez_ideal[qi];
  const fit = (x) => {      // Lagrange polynomial through the points
    let y = 0;
    pts.forEach(([xi, yi], i) => { let l = 1; pts.forEach(([xj], j) => { if (j !== i) l *= (x - xj) / (xi - xj); }); y += yi * l; });
    return y;
  };
  const curve = Array.from({ length: 41 }, (_, i) => [(5 * i) / 40, fit((5 * i) / 40)]);
  const ys = [...curve.map((p) => p[1]), target, final];
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const pad = Math.max(0.05, (hi - lo) * 0.15);
  lo -= pad; hi += pad;
  const X = (x) => mg.l + (x / 5.4) * (W - mg.l - mg.r);
  const Y = (y) => H - mg.b - ((y - lo) / (hi - lo)) * (H - mg.t - mg.b);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Zero-noise extrapolation plot" });
  for (let i = 0; i <= 3; i++) {
    const v = lo + ((hi - lo) * i) / 3;
    svg.append(s("line", { class: "gridline", x1: mg.l, x2: W - mg.r, y1: Y(v), y2: Y(v) }));
    svg.append(s("text", { x: mg.l - 6, y: Y(v) + 4, "text-anchor": "end", text: v.toFixed(2) }));
  }
  for (const x of [0, 1, 3, 5]) svg.append(s("text", { x: X(x), y: H - mg.b + 16, "text-anchor": "middle", text: String(x) }));
  svg.append(s("text", { class: "axis-title", x: (mg.l + W - mg.r) / 2, y: H - 3, "text-anchor": "middle", text: "noise scale λ" }));
  svg.append(s("line", { class: "refline", x1: mg.l, x2: W - mg.r, y1: Y(target), y2: Y(target) }));
  svg.append(s("text", { x: W - mg.r - 2, y: Y(target) - 5, "text-anchor": "end", text: "noise-free" }));
  svg.append(s("path", { d: curve.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join(" "),
    fill: "none", stroke: css("--s4"), "stroke-width": 1.8, "stroke-dasharray": "5 4" }));
  for (const [x, y] of pts) svg.append(s("circle", { cx: X(x), cy: Y(y), r: 4.5, fill: css("--s3") }));
  svg.append(s("circle", { cx: X(0), cy: Y(final), r: 5.5, fill: css("--surface-solid"), stroke: css("--s4"), "stroke-width": 2.5 }));
  const box = h("div", {}, svg, h("div", { class: "legend small" },
    h("span", {}, h("i", { style: { "--c": css("--s3") } }), rem ? "measured, readout-corrected" : "measured"),
    h("span", {}, h("i", { class: "dash", style: { "--c": css("--s4") } }), "fit → λ = 0")));
  return box;
}

// ---------------------------------------------------------------- Results: test-set study
export function renderMitigationStudy(card, t, devices) {
  const st = t.mitigation_study, set = st.settings;
  const aucKey = t.binary ? "auc" : "macro_auc", aucName = t.binary ? "AUC" : "macro-AUC";
  const wrap = h("div", { class: "study" });
  card.append(wrap);

  // ---- 1. device profiles x method
  let shots = 1000, metric = "accuracy";
  const tblBox = h("div", { style: { overflowX: "auto" } });
  const shotSw = h("div", { class: "segmented" }), metSw = h("div", { class: "segmented" });
  const methods = ["none", "rem", "zne", "both"];
  const drawTable = () => {
    const key = metric === "ez_err" ? "ez_err" : metric === "auc" ? aucKey : "accuracy";
    const better = (a, b) => (key === "ez_err" ? a < b - 1e-9 : a > b + 1e-9);
    const fmt = (v) => (key === "ez_err" ? v.toFixed(4) : pct(v));
    const tbl = h("table", { class: "data-table" });
    tbl.append(h("thead", {}, h("tr", {}, h("th", {}, "Profile"), h("th", {}, "2q / readout err"),
      ...methods.map((m) => h("th", {}, m === "none" ? "No mitigation" : m === "rem" ? "Readout" : m === "zne" ? "ZNE" : "Both")))));
    const tb = h("tbody");
    for (const d of devices) {
      const rows = Object.fromEntries(st.devices.filter((r) => r.id === d.id && r.shots === shots).map((r) => [r.method, r]));
      if (!rows.none) continue;
      const base = rows.none[key];
      tb.append(h("tr", {}, h("td", {}, d.name), h("td", {}, d.p2 ? `${errPct(d.p2)} / ${errPct(d.readout)}` : "—"),
        ...methods.map((m) => {
          const v = rows[m][key];
          const cls = m !== "none" && d.p2 ? (better(v, base) ? "up" : better(base, v) ? "down" : "") : "";
          return h("td", { class: cls }, fmt(v));
        })));
    }
    tbl.append(tb);
    tblBox.innerHTML = "";
    tblBox.append(tbl);
    shotSw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", Number(b.dataset.s) === shots));
    metSw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.m === metric));
  };
  for (const [v, l] of [[1000, "1,000 shots"], [0, "Exact"]]) shotSw.append(h("button", { "data-s": v, onclick: () => { shots = v; drawTable(); } }, l));
  for (const [v, l] of [["accuracy", "Accuracy"], ["auc", aucName], ["ez_err", "⟨Z⟩ error"]]) metSw.append(h("button", { "data-m": v, onclick: () => { metric = v; drawTable(); } }, l));
  wrap.append(h("div", {},
    h("div", { class: "card-head", style: { marginBottom: "4px" } }, h("h4", {}, "Error mitigation on device-like noise"), h("div", { class: "row-tools" }, shotSw, metSw)),
    h("p", { class: "lead" }, `The trained-ideal model on each device profile, with and without mitigation (${fmtInt(st.n_test)} test images,
      ${set.repeats} sampling runs at 1,000 shots). ⟨Z⟩ error = mean distance of the measured ⟨Z⟩ from the noise-free circuit, the quantity
      mitigation is designed to shrink. Green = better than no mitigation, red = worse.`),
    tblBox));
  drawTable();

  // ---- 2. sweeps: <Z> error vs gate error (ZNE) and vs readout error (REM)
  const sweepBox = h("div", { class: "grid grid-2" });
  const mk = (title, rows, xKey, grid, method, color, xLabel) => {
    const box = h("div"), lg = h("div", { class: "legend small" });
    const pick = (x, sh, m) => rows.find((r) => r[xKey] === x && r.shots === sh && r.method === m);
    const series = [
      { name: "No mitigation · exact", short: "none · exact", color: css("--s2"), values: grid.map((x) => pick(x, 0, "none").ez_err) },
      { name: `${method === "zne" ? "ZNE" : "Readout mitigation"} · exact`, short: `${method.toUpperCase()} · exact`, color, values: grid.map((x) => pick(x, 0, method).ez_err) },
      { name: "No mitigation · 1,000 shots", short: "none · 1k", color: css("--s2"), dash: true, values: grid.map((x) => pick(x, 1000, "none").ez_err) },
      { name: `${method === "zne" ? "ZNE" : "Readout mitigation"} · 1,000 shots`, short: `${method.toUpperCase()} · 1k`, color, dash: true, values: grid.map((x) => pick(x, 1000, method).ez_err) },
    ];
    const max = Math.max(...series.flatMap((x) => x.values));
    legend(lg, series);
    sweepBox.append(h("div", {}, h("h4", {}, title), lg, box));
    requestAnimationFrame(() => lineChart(box, {
      x: grid.map((_, i) => i), series, yDomain: [0, max * 1.1], xLabel, xFmt: (i) => errPct(grid[i]), yFmt: (v) => v.toFixed(max < 0.1 ? 3 : 2),
      height: 230, ariaLabel: title,
    }));
  };
  mk("Gate noise → zero-noise extrapolation", st.gate, "p", set.gate_grid, "zne", css("--s4"), "two-qubit gate error (no readout error)");
  mk("Readout error → readout-error mitigation", st.readout, "readout", set.readout_grid, "rem", css("--s3"), "readout error (no gate error)");

  // computed take-aways, so the text always matches the data
  const g = (p, sh, m) => st.gate.find((r) => r.p === p && r.shots === sh && r.method === m);
  const pMid = set.gate_grid.includes(0.01) ? 0.01 : set.gate_grid[2];
  const cut = 1 - g(pMid, 0, "zne").ez_err / Math.max(g(pMid, 0, "none").ez_err, 1e-9);
  const shotHurts = g(pMid, 1000, "zne").ez_err > g(pMid, 1000, "none").ez_err;
  wrap.append(h("div", {},
    h("p", { class: "lead" }, `Y axis: mean |⟨Z⟩ − noise-free ⟨Z⟩| over the test set (lower is better). With exact expectation values, ZNE removes
      ${pct(cut, 0)} of the gate-noise error at ${errPct(pMid)} gate error, and readout mitigation removes readout error completely. With 1,000 shots,
      ${shotHurts ? "ZNE is worse than doing nothing at that noise level: extrapolation multiplies the shot noise of each run (weights " +
        set.weights.map((w) => w.toFixed(3)).join(", ") + ", about 2.3× the standard deviation), and at low gate error that noise is larger than the bias it removes. It pays off only when gate noise dominates, or with more shots."
        : "ZNE still helps at that noise level, though it amplifies shot noise about 2.3×."}`),
    sweepBox));
}
