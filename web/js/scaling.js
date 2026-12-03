// Qubit scaling (scripts/train_scaling_6to12_qubit_models.py / notebook Part C): Results section + the per-image panel on Classify.
import { h, css, pct, fmtInt, prettyClass, attachTip } from "./util.js";
import { lineChart, legend } from "./charts.js";

const MODEL_STYLE = {
  "Logistic regression": { color: "--muted", short: "LogReg", dash: true },
  "MLP (size-matched)": { color: "--s1", short: "MLP" },
  "VQC, CNOT ring": { color: "--s2", short: "CNOT ring" },
  "VQC, CZ ring": { color: "--s3", short: "CZ ring" },
};
const MODELS = Object.keys(MODEL_STYLE);
const TITLES = { breast: "Breast ultrasound, 2 classes", path: "Colorectal tissue, 9 classes" };
const errPct = (v) => (v === 0 ? "0%" : `${+(v * 100).toFixed(2)}%`);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const std = (a) => (a.length < 2 ? 0 : Math.sqrt(a.reduce((s, v) => s + (v - mean(a)) ** 2, 0) / (a.length - 1)));
const shortName = (c) => { const p = prettyClass(c); return p.length > 22 ? p.slice(0, 20) + "…" : p; };

function domain(vals, pad = 0.03) {
  const lo = Math.max(0, Math.floor((Math.min(...vals) - pad) * 20) / 20);
  const hi = Math.min(1, Math.ceil((Math.max(...vals) + pad / 2) * 20) / 20);
  return [lo, Math.max(hi, lo + 0.1)];
}

// ====================================================================== Results page
export function renderScalingResults(body, tasks) {
  const avail = tasks.filter((t) => t.scaling && t.scaling.runs.length);
  if (!avail.length) return;
  let key = avail[0].key;
  const qs = [...new Set(avail.flatMap((t) => t.scaling.runs.map((r) => r.qubits)))].sort((a, b) => a - b);
  const qList = qs.length > 1 ? `${qs.slice(0, -1).join(", ")} and ${qs[qs.length - 1]}` : `${qs[0]}`;
  const card = h("div", { class: "card" });
  const sw = h("div", { class: "segmented" });
  const inner = h("div", { class: "study", style: { marginTop: "10px" } });
  card.append(
    h("div", { class: "card-head" }, h("h3", {}, `More qubits: ${qs[0]} → ${qs[qs.length - 1]}`), sw),
    h("p", { class: "lead muted", style: { maxWidth: "900px" } },
      `Every result above uses 6 qubits, so PCA squeezes the 512 ResNet18 features into 6 numbers. With angle encoding n qubits take n features:
       more qubits let the circuit see more of the image, but make it bigger, slower to simulate and exposed to more gate errors.
       Here every model is retrained with ${qList} qubits (= PCA features) with PennyLane
       (default.qubit up to 8 qubits, the C++ lightning.qubit simulator from 10). The classical MLP is resized at every n to match the circuit's parameter count.`),
    inner);
  for (const t of avail) {
    sw.append(h("button", { "data-k": t.key, onclick: () => { key = t.key; draw(); } }, TITLES[t.key].split(", ")[0]));
  }
  body.append(card);
  const draw = () => {
    sw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.k === key));
    inner.innerHTML = "";
    renderTaskScaling(inner, avail.find((t) => t.key === key));
  };
  draw();
}

function renderTaskScaling(wrap, t) {
  const sc = t.scaling, runs = sc.runs;
  const aucKey = t.binary ? "auc" : "macro_auc", aucName = t.binary ? "AUC" : "macro-AUC";
  const qubits = [...new Set(runs.map((r) => r.qubits))].sort((a, b) => a - b);
  const agg = (model, n, k) => runs.filter((r) => r.model === model && r.qubits === n).map((r) => r[k]).filter((v) => v != null);
  const seedsTxt = sc.seeds && sc.seeds.length > 1 ? `mean of ${sc.seeds.length} training seeds (hover for the spread)` : "one training seed";

  // ---------------------------------------------------------------- 1. accuracy vs qubits
  let metric = "auc";
  const box = h("div"), lg = h("div", { class: "legend" }), msw = h("div", { class: "segmented" });
  const drawAcc = () => {
    const k = metric === "auc" ? aucKey : "accuracy";
    const series = MODELS.filter((m) => runs.some((r) => r.model === m)).map((m) => ({
      name: m, short: MODEL_STYLE[m].short, color: css(MODEL_STYLE[m].color), dash: MODEL_STYLE[m].dash,
      values: qubits.map((n) => mean(agg(m, n, k))),
    }));
    legend(lg, series);
    lineChart(box, {
      x: qubits, xTicks: qubits, series, yDomain: domain(series.flatMap((s) => s.values)), height: 270,
      xLabel: "number of qubits = PCA features", xFmt: (n) => `${n}`, yFmt: (v) => pct(v, 0),
      ariaLabel: `Test ${k} versus number of qubits`,
    });
    msw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.m === metric));
  };
  for (const [m, label] of [["auc", aucName], ["accuracy", "Accuracy"]]) msw.append(h("button", { "data-m": m, onclick: () => { metric = m; drawAcc(); } }, label));
  wrap.append(h("div", {},
    h("div", { class: "card-head", style: { marginBottom: "4px" } }, h("h4", {}, "Accuracy as the circuit sees more features"), msw),
    h("p", { class: "lead" }, `Test set, ideal simulator, ${seedsTxt}. Feature variance kept by PCA: ` +
      qubits.map((n) => `${n} → ${pct(sc.pca_var[n] ?? 0, 0)}`).join(", ") + "."),
    lg, box));
  requestAnimationFrame(drawAcc);

  // ---------------------------------------------------------------- 2. table
  const tbl = h("table", { class: "data-table" });
  tbl.append(h("thead", {}, h("tr", {}, ...["Qubits", "PCA variance", "VQC params", "CNOT gates", ...MODELS.map((m) => `${MODEL_STYLE[m].short} ${aucName}`), "VQC train time"].map((c) => h("th", {}, c)))));
  const tb = h("tbody");
  for (const n of qubits) {
    const vals = MODELS.map((m) => agg(m, n, aucKey));
    const best = Math.max(...vals.map((v) => (v.length ? mean(v) : -1)));
    const params = agg("VQC, CNOT ring", n, "params")[0];
    const secs = [...agg("VQC, CNOT ring", n, "train_time_s"), ...agg("VQC, CZ ring", n, "train_time_s")];
    tb.append(h("tr", {},
      h("td", {}, `${n}`), h("td", {}, pct(sc.pca_var[n] ?? 0)), h("td", {}, params != null ? `${params}` : "—"), h("td", {}, `${2 * n}`),
      ...vals.map((v) => {
        const td = h("td", { class: v.length && mean(v) >= best ? "best" : "" }, v.length ? mean(v).toFixed(3) : "—");
        if (v.length > 1) attachTip(td, `<div class="tt-row"><span>mean ± std over ${v.length} seeds</span><b>${mean(v).toFixed(3)} ± ${std(v).toFixed(3)}</b></div>`);
        return td;
      }),
      h("td", {}, secs.length ? `${mean(secs) < 60 ? mean(secs).toFixed(0) + " s" : (mean(secs) / 60).toFixed(1) + " min"}` : "—")));
  }
  tbl.append(tb);
  wrap.append(h("div", {}, h("h4", {}, "All qubit counts"),
    h("p", { class: "lead" }, `Bold = best ${aucName} at that qubit count. Training time grows with 2ⁿ: each extra qubit doubles the state the simulator stores.`),
    h("div", { style: { overflowX: "auto" } }, tbl)));

  // ---------------------------------------------------------------- 3. noise vs qubits
  const noise = sc.noise || [];
  if (noise.length) {
    const ns = sc.noise_settings || {};
    const nq = [...new Set(noise.map((r) => r.qubits))].sort((a, b) => a - b);
    const levels = [...new Set(noise.map((r) => r.p))].sort((a, b) => a - b);
    const ramp = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"];
    const nk = t.binary ? "auc" : "accuracy", nkName = t.binary ? "AUC" : "accuracy";
    let ent = "VQC, CNOT ring";
    const nbox = h("div"), nlg = h("div", { class: "legend" }), esw = h("div", { class: "segmented" });
    const drawNoise = () => {
      const series = levels.map((p, i) => ({
        name: `gate error ${errPct(p)}${p === 0 ? " (shot noise only)" : ""}`, short: errPct(p), color: ramp[Math.round((i * (ramp.length - 1)) / Math.max(levels.length - 1, 1))],
        values: nq.map((n) => (noise.find((r) => r.model === ent && r.qubits === n && r.p === p) || {})[nk]),
      }));
      series.push({ name: "classical MLP (no quantum noise)", short: "MLP", color: css("--s1"), dash: true, values: nq.map((n) => mean(agg("MLP (size-matched)", n, nk))) });
      legend(nlg, series);
      lineChart(nbox, {
        x: nq, xTicks: nq, series, yDomain: domain(series.flatMap((s) => s.values).filter((v) => v != null), 0.05), height: 260,
        xLabel: "number of qubits", xFmt: (n) => `${n}`, yFmt: (v) => pct(v, 0), ariaLabel: `Test ${nkName} under gate noise versus qubits`,
      });
      esw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.e === ent));
    };
    for (const e of ["VQC, CNOT ring", "VQC, CZ ring"]) esw.append(h("button", { "data-e": e, onclick: () => { ent = e; drawNoise(); } }, e.replace("VQC, ", "")));
    wrap.append(h("div", {},
      h("div", { class: "card-head", style: { marginBottom: "4px" } }, h("h4", {}, "Bigger circuits under noise"), esw),
      h("p", { class: "lead" }, `Circuits trained on an ideal simulator, run at increasing two-qubit gate error with ${fmtInt(ns.shots || 200)} shots
        (${fmtInt(ns.test_images || 0)} test images). Up to 8 qubits PennyLane's default.mixed simulates the noise exactly;
        from 10 qubits Qiskit Aer samples one noisy trajectory per shot, so cost grows with shots × 2ⁿ and the noisy runs stop at ${Math.max(...nq)} qubits. The 12-qubit circuit has 24 two-qubit gates where the 6-qubit one has 12.`),
      nlg, nbox));
    requestAnimationFrame(drawNoise);
  }

  // ---------------------------------------------------------------- 4. why CNOT and CZ differ
  wrap.append(h("div", {}, h("h4", {}, "Why the CNOT and CZ rings behave so differently"),
    h("ul", { class: "lead", style: { paddingLeft: "18px", display: "grid", gap: "6px" } },
      h("li", { html: "<b>CZ ring:</b> CZ is diagonal, so it commutes with the Z measurement. ⟨Z₀⟩ depends only on features 0, 1 and n−1, <i>whatever n is</i>. The binary circuit measures only qubit 0, so extra qubits barely help it; the 9-class circuit measures every qubit, so together its outputs still see all features." }),
      h("li", { html: "<b>CNOT ring:</b> a CNOT copies Z from its target onto its control, so ⟨Z₀⟩ becomes a parity over all qubits. Every feature reaches the output — and so does every gate error." }),
      h("li", { html: "<b>Trade-off:</b> outputs that depend on everything are expressive but fragile (and prone to vanishing gradients); local outputs are robust and trainable, but each one sees less." }),
      h("li", { html: `With ${fmtInt(t.sizes.test)} test images ${t.binary ? "(BreastMNIST) differences of a few points are within noise; the PathMNIST curves are the reliable ones" : "the PathMNIST curves are reliable to about a point"}.` }))));
  if (sc.source) wrap.append(h("p", { class: "hint" }, `Source: ${sc.source}.`));
}

// ====================================================================== Classify page panel
// res = /api/scaling response; ctx = { classes, binary, trueLabel, pcaVar }
export function renderScalingPanel(el, res, ctx) {
  const { classes, binary, trueLabel } = ctx;
  const rows = res.rows;
  const argmax = (p) => p.indexOf(Math.max(...p));
  const last = rows[rows.length - 1];
  const focus = binary ? 1 : trueLabel != null ? trueLabel : argmax(last.CNOT_ideal);
  const focusName = shortName(classes[focus]);
  const noisy = res.noise > 0 || res.readout > 0 || res.shots > 0;

  const series = [
    { name: "Classical MLP (size-matched)", short: "MLP", color: css("--s1"), dash: true, values: rows.map((r) => r.classical[focus]) },
    { name: `VQC, CNOT ring${noisy ? ", noisy" : ""}`, short: "CNOT", color: css("--s2"), values: rows.map((r) => r[noisy ? "CNOT_noisy" : "CNOT_ideal"][focus]) },
    { name: `VQC, CZ ring${noisy ? ", noisy" : ""}`, short: "CZ", color: css("--s3"), values: rows.map((r) => r[noisy ? "CZ_noisy" : "CZ_ideal"][focus]) },
  ];
  el.innerHTML = "";
  const lg = h("div", { class: "legend" }), chart = h("div");
  el.append(lg, chart);
  legend(lg, series);
  lineChart(chart, {
    x: rows.map((r) => r.qubits), xTicks: rows.map((r) => r.qubits), series, yDomain: [0, 1], height: 220,
    xLabel: "number of qubits = PCA features", yLabel: `P(${focusName.length > 16 ? (trueLabel != null ? "true class" : "top class") : focusName})`,
    xFmt: (n) => `${n}`, yFmt: (v) => pct(v, 0),
    hlines: [binary ? { y: 0.5, label: "decision threshold" } : { y: 1 / classes.length, label: "random guess" }],
    ariaLabel: "Predicted probability versus number of qubits",
  });

  const cell = (p) => {
    const k = argmax(p);
    const right = trueLabel != null ? k === trueLabel : null;
    return h("td", { class: right == null ? "" : right ? "sc-ok" : "sc-bad", title: prettyClass(classes[k]) },
      `${binary ? (k ? "Malig." : "Benign") : shortName(classes[k]).split(" ")[0]} ${pct(p[k], 0)}`, right == null ? null : h("b", {}, right ? " ✓" : " ✗"));
  };
  const heads = ["Qubits", "MLP", "CNOT ring", ...(noisy ? ["CNOT noisy"] : []), "CZ ring", ...(noisy ? ["CZ noisy"] : [])];
  const tbl = h("table", { class: "data-table sc-table" }, h("thead", {}, h("tr", {}, ...heads.map((c) => h("th", {}, c)))));
  const tb = h("tbody");
  for (const r of rows) {
    tb.append(h("tr", { class: `sc-row ${r.qubits === ctx.selected ? "sc-sel" : ""}`, title: "Use this circuit size for the predictions above",
      onclick: ctx.pick ? () => ctx.pick(r.qubits) : null }, h("td", {}, `${r.qubits}`), cell(r.classical), cell(r.CNOT_ideal), noisy ? cell(r.CNOT_noisy) : null,
      cell(r.CZ_ideal), noisy ? cell(r.CZ_noisy) : null));
  }
  tbl.append(tb);
  el.append(h("div", { style: { overflowX: "auto", marginTop: "10px" } }, tbl),
    h("p", { class: "hint", style: { marginTop: "8px" } },
      `Each row is a separate model trained with that many qubits (the image is compressed to n PCA features). Click a row to use it above. ` +
      (noisy ? `Noisy columns use the hardware settings on the left (${res.shots ? fmtInt(res.shots) + " shots" : "exact up to 8 qubits, 1,000 shots on Qiskit Aer from 10"}). ` : "") +
      (trueLabel != null ? "✓ / ✗ against the true label." : "")));
}
