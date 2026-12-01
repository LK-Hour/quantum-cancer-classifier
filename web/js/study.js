// Results → "Noise, shots and devices" study for one task.
import { h, css, pct, fmtInt, attachTip } from "./util.js";
import { lineChart, legend } from "./charts.js";

// sequential blue ramp (validated reference palette), light → dark
const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
const errPct = (v) => (v === 0 ? "0%" : `${+(v * 100).toFixed(v < 0.001 ? 3 : 2)}%`);
const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp`;

export function renderStudy(card, t, devices) {
  const st = t.study;
  const aucKey = t.binary ? "auc" : "macro_auc", aucName = t.binary ? "AUC" : "macro-AUC";
  const classicalAcc = Object.values(t.metrics)[0].accuracy;
  const wrap = h("div", { class: "study" });
  card.append(wrap);

  // -------------------------------------------------------------- 1. devices
  const devRows = st.devices.map((r) => ({ ...r, dev: devices.find((d) => d.id === r.id) })).filter((r) => r.dev);
  const ref = devRows.find((r) => r.id === "ideal");
  const refAcc = ref.ideal_0.accuracy;
  let metric = "accuracy";
  const devBox = h("div");
  const metricSw = h("div", { class: "segmented" });
  const drawDevices = () => {
    devBox.innerHTML = "";
    const key = metric === "accuracy" ? "accuracy" : aucKey;
    const refV = ref.ideal_0[key];
    const vals = devRows.map((r) => r.ideal_1000[key]);
    const lo = Math.max(0, Math.min(...vals, refV) - 0.1);
    const span = 1 - lo;
    const bars = h("div", { class: "bars" });
    for (const r of devRows) {
      const v = r.ideal_1000[key];
      const row = h("div", { class: "brow" },
        h("div", { class: "bname" }, r.dev.name, h("small", {}, r.dev.p2 ? `${r.dev.tech} · 2q ${errPct(r.dev.p2)} · readout ${errPct(r.dev.readout)}` : "exact reference, no noise")),
        h("div", { class: "btrack" },
          h("div", { class: "bfill", style: { width: `${((v - lo) / span) * 100}%`, "--series": css(r.id === "ideal" ? "--s1" : "--s2") } }),
          h("div", { class: "bref", style: { left: `${((refV - lo) / span) * 100}%` } })),
        h("div", { class: "bval" }, pct(v), h("span", { class: "bdelta" }, r.id === "ideal" ? "reference" : signed(v - refV))));
      attachTip(row, `<div class="tt-title">${r.dev.name}</div>
        <div class="tt-row"><span>${metric === "accuracy" ? "accuracy" : aucName}, 1,000 shots</span><b>${pct(v)}</b></div>
        <div class="tt-row"><span>ideal simulator (exact)</span><b>${pct(refV)}</b></div>
        ${r.aware_1000 ? `<div class="tt-row"><span>noise-aware model (trained at ${errPct(r.aware_train_p)})</span><b>${pct(r.aware_1000[key])}</b></div>` : ""}`);
      bars.append(row);
    }
    devBox.append(h("div", { class: "legend small", style: { marginBottom: "10px" } },
      h("span", {}, h("i", { style: { "--c": css("--s2") } }), "trained-ideal model on the device profile, 1,000 shots"),
      h("span", {}, h("i", { style: { "--c": css("--text") } }), "black tick = ideal simulator")), bars);
    metricSw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.m === metric));
  };
  for (const [m, label] of [["accuracy", "Accuracy"], ["auc", aucName]]) {
    metricSw.append(h("button", { "data-m": m, onclick: () => { metric = m; drawDevices(); } }, label));
  }

  const tbl = h("table", { class: "data-table dev-table" });
  tbl.append(h("thead", {}, h("tr", {}, ...["Profile", "2-qubit err", "1-qubit err", "Readout err", "Accuracy", aucName, "Noise-aware acc.", "Δ acc vs ideal"].map((c) => h("th", {}, c)))));
  const tb = h("tbody");
  for (const r of devRows) {
    const a = r.ideal_1000;
    tb.append(h("tr", {},
      h("td", {}, r.dev.name), h("td", {}, errPct(r.dev.p2)), h("td", {}, errPct(r.dev.p1)), h("td", {}, errPct(r.dev.readout)),
      h("td", {}, a.accuracy.toFixed(3)), h("td", {}, a[aucKey].toFixed(3)),
      h("td", {}, r.aware_1000 ? r.aware_1000.accuracy.toFixed(3) : "—"),
      h("td", {}, r.id === "ideal" ? "—" : signed(a.accuracy - refAcc))));
  }
  tbl.append(tb);
  wrap.append(h("div", {},
    h("div", { class: "card-head", style: { marginBottom: "4px" } }, h("h4", {}, "Ideal simulator vs device-like noise"), metricSw),
    h("p", { class: "lead" }, `The same trained circuit, run on a simulator configured with each device's approximate published error rates
      (gate errors + readout error, 1,000 shots, averaged over ${st.repeats} sampling runs). This is a noise model of each chip, not a run on the
      real hardware: real devices add effects we don't simulate (idle decoherence, crosstalk, extra SWAP gates), so treat these as optimistic.
      With ${fmtInt(t.sizes.test)} test images one image is ${(100 / t.sizes.test).toFixed(1)} pp, so differences of a few images are within chance —
      noise can even push a borderline case across the 0.5 threshold the "right" way.`),
    devBox, h("div", { style: { overflowX: "auto", marginTop: "14px" } }, tbl)));
  drawDevices();

  // -------------------------------------------------------------- 2. accuracy vs gate error
  const grid = st.grid;
  const labels = st.noise_grid.map((p) => errPct(p));
  const pick = (model, p, shots, tp) => grid.find((g) => g.model === model && g.p === p && g.shots === shots && (tp == null || g.train_p === tp));
  const aware = [...new Set(grid.filter((g) => g.model === "aware").map((g) => g.train_p))];
  const lineBox = h("div"), lg = h("div", { class: "legend" });
  const lineSw = h("div", { class: "segmented" });
  let lineMetric = "accuracy";
  const drawLine = () => {
    const key = lineMetric === "accuracy" ? "accuracy" : aucKey;
    const matched = st.noise_grid.map((p) => {
      if (p === 0 || !aware.length) return pick("ideal", p, 1000)[key];
      const tp = aware.reduce((a, b) => (Math.abs(b - p) < Math.abs(a - p) ? b : a));
      return pick("aware", p, 1000, tp)[key];
    });
    const series = [
      { name: "Trained ideal · exact", short: "ideal · exact", color: css("--s1"), values: st.noise_grid.map((p) => pick("ideal", p, 0)[key]) },
      { name: "Trained ideal · 1,000 shots", short: "ideal · 1k shots", color: css("--s2"), values: st.noise_grid.map((p) => pick("ideal", p, 1000)[key]) },
      { name: "Noise-aware (closest level) · 1,000 shots", short: "noise-aware", color: css("--s3"), values: matched },
    ];
    legend(lg, series);
    lineChart(lineBox, {
      x: st.noise_grid.map((_, i) => i), series, yDomain: [0, 1], xLabel: "two-qubit gate error (one-qubit = ÷10, no readout error)",
      xFmt: (i) => labels[i], yFmt: (v) => pct(v, 0), height: 260,
      hlines: lineMetric === "accuracy" ? [{ y: classicalAcc, label: `classical MLP ${pct(classicalAcc, 0)}` }] : [{ y: 0.5, label: "chance" }],
      ariaLabel: `Quantum ${lineMetric} versus gate error`,
    });
    lineSw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.m === lineMetric));
  };
  for (const [m, label] of [["accuracy", "Accuracy"], ["auc", aucName]]) {
    lineSw.append(h("button", { "data-m": m, onclick: () => { lineMetric = m; drawLine(); } }, label));
  }
  wrap.append(h("div", {},
    h("div", { class: "card-head", style: { marginBottom: "4px" } }, h("h4", {}, "Gate noise: trained ideal vs noise-aware"), lineSw),
    h("p", { class: "lead" }, `Noise-aware models were trained on a noisy simulator (${aware.map(errPct).join(", ")}); at each noise level the one trained
      closest to it is used. The x axis is not to scale.`), lg, lineBox));
  requestAnimationFrame(drawLine);

  // -------------------------------------------------------------- 3. heatmap noise x shots
  const shotsCols = st.shots_grid;
  const accs = grid.filter((g) => g.model === "ideal").map((g) => g.accuracy);
  const lo = Math.min(...accs), hi = Math.max(...accs);
  const heat = h("table", { class: "heat" });
  heat.append(h("thead", {}, h("tr", {}, h("th", { class: "rowh" }, "gate error ↓ / shots →"), ...shotsCols.map((s) => h("th", {}, s ? fmtInt(s) : "exact")))));
  const hb = h("tbody");
  for (const p of st.noise_grid) {
    const tr = h("tr", {}, h("th", { class: "rowh" }, errPct(p)));
    for (const s of shotsCols) {
      const g = pick("ideal", p, s);
      const k = Math.round(((g.accuracy - lo) / Math.max(hi - lo, 1e-9)) * (RAMP.length - 1));
      const td = h("td", { style: { background: RAMP[k], color: k >= 7 ? "#fff" : "#0b1a2e" } }, pct(g.accuracy, 1));
      attachTip(td, `<div class="tt-title">${errPct(p)} gate error · ${s ? fmtInt(s) + " shots" : "exact"}</div>
        <div class="tt-row"><span>accuracy</span><b>${pct(g.accuracy)}</b></div><div class="tt-row"><span>${aucName}</span><b>${pct(g[aucKey])}</b></div>`);
      tr.append(td);
    }
    hb.append(tr);
  }
  heat.append(hb);
  wrap.append(h("div", {},
    h("h4", {}, "Accuracy across gate error × shots (trained-ideal model)"),
    h("p", { class: "lead" }, `Darker = more accurate (range ${pct(lo)}–${pct(hi)}). Few shots add sampling noise; gate errors shrink the signal. Hover a cell for ${aucName}.`),
    h("div", { style: { overflowX: "auto" } }, heat)));
}
