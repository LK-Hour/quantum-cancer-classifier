import { $, $$, h, css, clearCssCache, pct, fmtInt, debounce, setRangeFill, toast, prettyClass, deg, qColor } from "./util.js";
import { api } from "./api.js";
import { lineChart, legend } from "./charts.js";
import { Lab } from "./lab.js";
import { PRESETS } from "./presets.js";
import { TERMS } from "./explain.js";
import { redrawAll } from "./bloch.js";
import { renderStudy } from "./study.js";
import { renderScalingResults, renderScalingPanel } from "./scaling.js";
import { renderMitigationDetail, renderMitigationStudy } from "./mitigation.js";

const TASK_TITLES = { breast: "Breast ultrasound", path: "Colorectal tissue" };
const TASK_SUB = { breast: "2 classes", path: "9 classes" };
const SERIES = { classical: "--s1", ideal: "--s2", noisy: "--s3", mitigated: "--s4" };
const MODELS = [["classical", "Classical"], ["ideal", "Quantum · ideal"], ["noisy", "Quantum · noisy"], ["mitigated", "Quantum · mitigated"]];
const MIT_SHORT = { rem: "readout mitigation", zne: "ZNE", both: "readout mitigation + ZNE" };

const state = {
  meta: null, task: "breast",
  hw: { device: "ideal", noise: 0, p1: null, readout: 0, shots: 1000, model: "ideal", qubits: 6, ring: "CNOT", mitigation: "none" },
  blob: null, imageURL: null, source: null, result: null, x: null, labResult: null,
  gallery: { cls: "", seed: 1, items: [] },
  tested: { breast: new Map(), path: new Map() },      // id -> {classical, ideal, noisy, mitigated?} correctness
  mitView: {},                                         // which qubit the ZNE plot shows
  labSource: "preset", preset: "bell", sliderTask: "breast", z: [0.8, -0.5, 0.3, 1.2, -1.0, 0.4],
};
let lab;
const hwParams = () => ({ noise: state.hw.noise, p1: state.hw.p1, readout: state.hw.readout, shots: state.hw.shots, model: state.hw.model,
  qubits: state.hw.qubits, ring: state.hw.ring, mitigation: state.hw.mitigation });
const isDemoCircuit = () => state.hw.qubits === 6 && state.hw.ring === "CNOT";
const argmax = (p) => p.indexOf(Math.max(...p));
const deviceById = (id) => state.meta.devices.find((d) => d.id === id);

// ====================================================================== boot
async function boot() {
  initTheme();
  initNav();
  lab = new Lab();
  try {
    state.meta = await api.meta();
  } catch (e) {
    $("#device-chip").innerHTML = `<span class="dot" style="background:var(--g-x)"></span><span>server offline</span>`;
    toast("Could not reach the server: " + e.message, true);
    return;
  }
  $("#device-chip").innerHTML = `<span class="dot"></span><span>Models loaded · ${state.meta.device === "cuda" ? "GPU" : "CPU"}</span>`;
  initHardware();
  initClassify();
  initLab();
  renderResults();
  renderLearn();
  route();
}

// ====================================================================== theme + nav
function initTheme() {
  $("#theme-btn").onclick = () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("qcl-theme", root.dataset.theme); } catch (e) { /* storage unavailable */ }
    rethemed();
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rethemed);
}

function rethemed() {
  clearCssCache();
  redrawAll();
  if (state.result) renderPrediction();
  renderTally();
  renderResults();
  if (lab.trace) lab.load(lab.trace, lab.ctx, { keepStep: true });
}

function initNav() {
  $$("#nav button").forEach((b) => (b.onclick = () => { location.hash = b.dataset.view; }));
  window.addEventListener("hashchange", route);
}

function route() {
  const [view, query] = (location.hash.slice(1) || "classify").split("?");
  const v = ["classify", "lab", "results", "learn"].includes(view) ? view : "classify";
  $$(".view").forEach((el) => el.classList.toggle("active", el.id === `view-${v}`));
  $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
  const params = new URLSearchParams(query || "");
  if (v === "classify" && params.get("example") != null) {
    const go = () => { const btn = $$("#examples button")[Number(params.get("example"))]; if (btn) btn.click(); else setTimeout(go, 200); };
    go();
  }
  if (v === "classify" && params.get("device")) { setDevice(params.get("device")); }
  if (v === "lab") {
    if (params.get("preset")) { state.preset = params.get("preset"); setSource("preset"); }
    if (params.get("step")) setTimeout(() => lab.goto(Number(params.get("step")), { duration: 0 }), 400);
    requestAnimationFrame(() => redrawAll());
  }
  window.scrollTo({ top: 0 });
}

// ====================================================================== hardware settings (shared by Classify and Lab)
function initHardware() {
  for (const sel of [$("#device"), $("#lab-device")]) {
    sel.append(h("option", { value: "custom" }, "Custom (sliders)"));
    for (const d of state.meta.devices) sel.append(h("option", { value: d.id }, d.p2 ? `${d.name} · ${d.tech}` : d.name));
    sel.onchange = () => { setDevice(sel.value); rerun(); };
  }
  const bind = (ids, key, toNum = Number) => ids.forEach((id) => $(id).addEventListener("input", (e) => {
    state.hw[key] = toNum(e.target.value);
    state.hw.device = "custom";
    if (key === "noise") state.hw.p1 = null;      // one-qubit error follows noise/10 in custom mode
    syncHardware();
    rerun();
  }));
  bind(["#noise", "#lab-noise"], "noise");
  bind(["#readout", "#lab-readout"], "readout");
  ["#shots", "#lab-shots"].forEach((id) => $(id).addEventListener("input", (e) => { state.hw.shots = Number(e.target.value); syncHardware(); rerun(); }));
  $$("#model-switch button").forEach((b) => (b.onclick = () => { state.hw.model = b.dataset.model; syncHardware(); rerun(); }));
  $$("#mitigation-switch button").forEach((b) => (b.onclick = () => { state.hw.mitigation = b.dataset.mit; syncHardware(); refreshPrediction(); }));
  $$("#ring-switch button").forEach((b) => (b.onclick = () => { state.hw.ring = b.dataset.ring; syncCircuit(); refreshPrediction(); }));
  syncCircuit();
  syncHardware();
}

// ---- circuit size: 6 qubits + CNOT = the demo model (Circuit Lab, noise-aware); everything else from scripts/train_scaling_6to12_qubit_models.py
function circuitOptions(key = state.task) {
  const sc = taskMeta(key).scaling;
  return [...new Set([6, ...(sc ? sc.models : [])])].sort((a, b) => a - b);
}

// 14 qubits: not trained (hardware limitation of the simulating CPU, see report §7)
const HW_LIMIT_14 = "14 qubits: not trained — hardware limitation. Simulating a 14-qubit circuit on the full PathMNIST dataset takes ~2.6 h per epoch on our CPU (each extra qubit doubles the cost), so the study stops at 12 qubits.";

function syncCircuit() {
  const opts = circuitOptions();
  const scaled = opts.length > 1;
  if (!opts.includes(state.hw.qubits) || (!scaled && state.hw.ring !== "CNOT")) { state.hw.qubits = 6; state.hw.ring = "CNOT"; }
  $("#circuit-field").classList.toggle("hidden", !scaled);
  const sw = $("#qubit-switch");
  sw.innerHTML = "";
  for (const n of opts) {
    sw.append(h("button", { class: n === state.hw.qubits ? "active" : "", onclick: () => { state.hw.qubits = n; syncCircuit(); refreshPrediction(); } }, `${n}`));
  }
  if (!opts.includes(14)) sw.append(h("button", { class: "limited", disabled: true, title: HW_LIMIT_14 }, "14"));
  $$("#ring-switch button").forEach((b) => b.classList.toggle("active", b.dataset.ring === state.hw.ring));
  $("#circuit-out").textContent = `${state.hw.qubits} qubits · ${state.hw.ring} ring`;
  const demo = isDemoCircuit();
  const limitNote = opts.includes(14) ? "" : " 14 qubits: hardware limitation (simulation too slow on our CPU, ~2.6 h per training epoch), not trained.";
  $("#circuit-note").textContent = (demo
    ? "n qubits = n PCA features. 6 qubits + CNOT ring is the main demo model (Circuit Lab, noise-aware training)."
    : `${state.hw.qubits} PCA features → ${state.hw.qubits} qubits, ${2 * state.hw.qubits} ${state.hw.ring}s. Trained on PennyLane's ideal simulator; with noise it runs on default.mixed (≤ 8 qubits) or Qiskit Aer (10–12 qubits). Circuit Lab keeps showing the 6-qubit model.`) + limitNote;
  $$("#model-switch button").forEach((b) => { if (b.dataset.model === "aware") b.disabled = !demo; });
  syncMitigationNote();
}

function syncMitigationNote() {
  const notes = {
    none: "Post-processing that estimates the noise-free result from extra circuit runs. No extra qubits, unlike error correction.",
    rem: "Readout-error mitigation: 2 calibration circuits measure how often 0 and 1 are misread; that confusion matrix is inverted to correct ⟨Z⟩. Fixes readout error, not gate error.",
    zne: "Zero-noise extrapolation: run the circuit at 1×, 3× and 5× gate noise (gate folding) and extrapolate ⟨Z⟩ back to zero noise. Fixes gate error, not readout error; amplifies shot noise.",
    both: "Readout mitigation at each noise scale, then zero-noise extrapolation: 5 circuit runs in total.",
  };
  $("#mitigation-note").textContent = notes[state.hw.mitigation] + (isDemoCircuit() || state.hw.mitigation === "none" ? ""
    : " For 6–12 qubit models every circuit is sampled (Qiskit Aer from 10 qubits), so expect a few extra seconds, and no mitigated noise curve is drawn.");
}

function setDevice(id) {
  const d = deviceById(id);
  state.hw.device = d ? id : "custom";
  if (d) {
    state.hw.noise = +(d.p2 * 100).toFixed(3);
    state.hw.p1 = +(d.p1 * 100).toFixed(4);
    state.hw.readout = +(d.readout * 100).toFixed(3);
  }
  syncHardware();
}

const fmtErr = (v) => (v === 0 ? "0%" : v < 0.1 ? `${+v.toFixed(3)}%` : `${+v.toFixed(2)}%`);

function syncHardware() {
  const hw = state.hw;
  for (const [ids, v, f] of [[["#noise", "#lab-noise"], hw.noise, fmtErr], [["#readout", "#lab-readout"], hw.readout, fmtErr],
    [["#shots", "#lab-shots"], hw.shots, (x) => (x ? fmtInt(x) : "exact")]]) {
    for (const id of ids) {
      const inp = $(id);
      inp.value = v;
      setRangeFill(inp);
      $(`${id}-out`).textContent = f(v);
    }
  }
  $("#device").value = hw.device; $("#lab-device").value = hw.device;
  $$("#model-switch button").forEach((b) => b.classList.toggle("active", b.dataset.model === hw.model));
  $$("#mitigation-switch button").forEach((b) => b.classList.toggle("active", b.dataset.mit === hw.mitigation));
  syncMitigationNote();
  const d = deviceById(hw.device);
  const p1 = hw.p1 ?? hw.noise / 10;
  $("#device-note").innerHTML = d && d.p2
    ? `Simulated with ${d.name}'s approximate published error rates: two-qubit ${fmtErr(d.p2 * 100)}, one-qubit ${fmtErr(d.p1 * 100)}, readout ${fmtErr(d.readout * 100)}. Not a run on the real chip.`
    : hw.device === "ideal" ? "Perfect qubits: no gate or readout errors." : `Custom: one-qubit gate error = ${fmtErr(p1)} (gate error ÷ 10).`;
}

const rerun = debounce(() => { refreshPrediction(); refreshLab(true); }, 220);

// ====================================================================== classify
function initClassify() {
  const sw = $("#task-switch");
  for (const t of state.meta.tasks) {
    sw.append(h("button", { "data-task": t.key, class: t.key === state.task ? "active" : "", onclick: () => selectTask(t.key) },
      `${TASK_TITLES[t.key]} · ${TASK_SUB[t.key]}`));
  }
  const file = $("#file"), drop = $("#drop");
  file.onchange = () => file.files[0] && useUpload(file.files[0]);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("drag");
    if (e.dataTransfer.files[0]) useUpload(e.dataTransfer.files[0]);
  });
  $("#gallery-class").onchange = (e) => { state.gallery.cls = e.target.value; loadGallery(); };
  $("#gallery-shuffle").onclick = () => { state.gallery.seed++; loadGallery(); };
  $("#to-lab").onclick = () => { setSource("image"); location.hash = "lab"; };
  fillClassFilter();
  loadGallery();
  renderTally();
  resetScalingCard();
}

const taskMeta = (key = state.task) => state.meta.tasks.find((t) => t.key === key);

function fillClassFilter() {
  const sel = $("#gallery-class");
  sel.innerHTML = "";
  sel.append(h("option", { value: "" }, "All classes"));
  taskMeta().classes.forEach((c, i) => sel.append(h("option", { value: i }, `${prettyClass(c)} (${fmtInt(taskMeta().test_counts[i] || 0)})`)));
  sel.value = state.gallery.cls;
  $("#drop-hint").textContent = state.task === "breast" ? "Grayscale breast ultrasound · PNG or JPG" : "Colour H&E tissue patch · PNG or JPG";
}

function selectTask(key) {
  if (key === state.task) return;
  state.task = key;
  $$("#task-switch button").forEach((b) => b.classList.toggle("active", b.dataset.task === key));
  state.result = null; state.blob = null; state.source = null; state.x = null; state.labResult = null; state.gallery.cls = "";
  resetScalingCard();
  syncCircuit();
  $("#preview").classList.add("hidden"); $("#drop-ph").classList.remove("hidden");
  $("#result").classList.add("hidden"); $("#result-empty").classList.remove("hidden");
  $("#to-lab").disabled = true;
  $("#sweep-chart").innerHTML = `<div class="empty small">The curve appears after a prediction.</div>`;
  $("#sweep-legend").innerHTML = "";
  $("#features").innerHTML = `<div class="empty small">ResNet18 → PCA gives n numbers; each one turns one qubit.</div>`;
  fillClassFilter();
  loadGallery();
  renderTally();
  renderSourcePanel();
}

async function loadGallery() {
  const box = $("#examples");
  try {
    const res = await api.samples(state.task, 12, state.gallery.cls, state.gallery.seed);
    state.gallery.items = res.items;
  } catch (e) { toast(e.message, true); return; }
  box.innerHTML = "";
  if (!state.gallery.items.length) box.append(h("div", { class: "gallery-empty" }, "No test images available for this dataset yet — upload your own image above."));
  for (const it of state.gallery.items) {
    const label = prettyClass(it.label_name);
    const btn = h("button", { title: `True label: ${label} (test image #${it.id})`, "data-id": it.id, onclick: () => useTestImage(it) },
      h("img", { src: it.url, alt: `Test image, true label ${label}`, loading: "lazy" }), h("span", {}, label));
    box.append(btn);
  }
  markGallery();
}

function markGallery() {
  const tested = state.tested[state.task];
  $$("#examples button").forEach((b) => {
    const id = Number(b.dataset.id);
    b.classList.toggle("selected", state.source && state.source.kind === "test" && state.source.id === id);
    b.querySelector(".mark")?.remove();
    const t = tested.get(id);
    if (t) b.append(h("i", { class: `mark ${t.noisy ? "ok" : "bad"}`, title: `Noisy quantum model was ${t.noisy ? "right" : "wrong"}` }, t.noisy ? "✓" : "✗"));
  });
}

function showPreview(url) {
  const img = $("#preview");
  img.src = url;
  img.classList.remove("hidden");
  $("#drop-ph").classList.add("hidden");
}

async function useTestImage(it) {
  state.source = { kind: "test", id: it.id, label: it.label };
  state.blob = null;
  state.imageURL = it.url;
  showPreview(it.url);
  markGallery();
  await classifyWith(() => api.classifyTest(state.task, it.id, hwParams()));
}

async function useUpload(blob) {
  state.source = { kind: "upload" };
  state.blob = blob;
  if (state.imageURL && state.imageURL.startsWith("blob:")) URL.revokeObjectURL(state.imageURL);
  state.imageURL = URL.createObjectURL(blob);
  showPreview(state.imageURL);
  markGallery();
  await classifyWith(() => api.classify(blob, state.task, hwParams()));
}

async function classifyWith(call) {
  $("#drop").classList.add("loading");
  try {
    state.result = await call();
    state.x = state.result.x || null;
    state.inputCheck = state.result.input_check || null;     // out-of-distribution verdict for this image
    state.showAnyway = false;
    afterResult();
    refreshScaling();
    $("#to-lab").disabled = false;
    if (state.labSource !== "sliders") state.labSource = "image";
    renderSourcePanel();
    if (state.labSource === "image") loadImageTrace(false);
  } catch (e) {
    toast(e.message, true);
  } finally {
    $("#drop").classList.remove("loading");
  }
}

async function refreshPrediction() {
  const r = state.result;
  if (!r) return;
  try {
    state.result = state.x ? await api.runX(r.task, state.x, hwParams(), r.true_label) : await api.run(r.task, r.z, hwParams(), r.true_label);
    afterResult();
  } catch (e) { toast(e.message, true); }
  refreshScaling();
}

// "Same image, more qubits": one model set per qubit count (scripts/train_scaling_6to12_qubit_models.py)
const hasScalingModels = (key = state.task) => { const sc = taskMeta(key).scaling; return !!(sc && sc.models.length); };
const SCALING_EMPTY = `<div class="empty small">Pick an image to see how its prediction changes with 6 to 12 qubits.</div>`;

function resetScalingCard() {
  $("#scaling-card").classList.toggle("hidden", !hasScalingModels());
  $("#scaling-body").innerHTML = SCALING_EMPTY;
}

let scalingReq = 0;
async function refreshScaling() {
  const r = state.result;
  if (!r || !state.x || !hasScalingModels(r.task)) return;
  if (predictionWithheld()) { $("#scaling-body").innerHTML = `<div class="empty small">Withheld: this image is not like the training data.</div>`; return; }
  const id = ++scalingReq;
  $("#scaling-card").classList.add("busy");
  try {
    const res = await api.scaling(r.task, state.x, hwParams());
    if (id !== scalingReq || state.result?.task !== r.task) return;
    renderScalingPanel($("#scaling-body"), res, { classes: r.classes, binary: r.classes.length === 2, trueLabel: r.true_label,
      selected: state.hw.qubits, pick: (n) => { state.hw.qubits = n; syncCircuit(); refreshPrediction(); } });
  } catch (e) { toast(e.message, true); }
  finally { if (id === scalingReq) $("#scaling-card").classList.remove("busy"); }
}

// The server checks every image against the training data (qcancer/ood.py). If it fails, predictions are withheld
// until the user asks to see them: a classifier always picks one of its classes, even for a photo of a dog.
const predictionWithheld = () => !!(state.inputCheck && !state.inputCheck.in_distribution && !state.showAnyway);
const WARN_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>`;

function afterResult() {
  const r = state.result;
  if (r.true_label != null && state.source && state.source.kind === "test" && !predictionWithheld()) {
    const P = r.predictions;
    const prev = state.tested[r.task].get(state.source.id) || {};
    state.tested[r.task].set(state.source.id, {
      classical: argmax(P.classical) === r.true_label, ideal: argmax(P.ideal) === r.true_label, noisy: argmax(P.noisy) === r.true_label,
      mitigated: P.mitigated ? argmax(P.mitigated) === r.true_label : prev.mitigated,
    });
  }
  renderPrediction();
  renderTally();
  markGallery();
}

function renderTally() {
  const el = $("#tally");
  const tested = [...state.tested[state.task].values()];
  el.innerHTML = "";
  if (!tested.length) return;
  el.append(h("div", { class: "hint" }, `Your score on the ${tested.length} test image${tested.length > 1 ? "s" : ""} you tried (noisy = current hardware setting):`));
  for (const [key, name] of MODELS) {
    const rows = tested.filter((t) => t[key] !== undefined);
    if (!rows.length) continue;
    const c = rows.filter((t) => t[key]).length;
    el.append(h("div", { class: "row", style: { "--series": css(SERIES[key]) } },
      h("span", {}, name), h("b", {}, `${c} / ${rows.length} right`),
      h("div", { class: "bar" }, h("i", { style: { width: `${(c / rows.length) * 100}%` } }))));
  }
}

function renderPrediction() {
  const r = state.result, cls = r.classes, binary = cls.length === 2;
  const demo = !!r.trace;
  const nq = r.qubits || 6;
  if (!r.params) {      // older server: take the demo model's parameter counts from /api/meta
    const pc = Object.values(taskMeta(r.task).params || {});
    r.params = { classical: pc[0] ?? "?", quantum: pc[1] ?? "?" };
  }
  $("#result-empty").classList.add("hidden");
  $("#result").classList.remove("hidden");

  const P = r.predictions;
  const pc = argmax(P.classical), pi = argmax(P.ideal), pn = argmax(P.noisy);
  const truth = r.true_label;
  const d = deviceById(state.hw.device);
  const hwName = d ? d.name : `${fmtErr(r.noise)} gate error${r.readout ? ` · ${fmtErr(r.readout)} readout` : ""}`;
  const shotsTxt = r.shots ? `${fmtInt(r.shots)} shots` : "exact";
  const cards = [
    { key: "classical", kind: "Classical", name: demo ? `${binary ? "Tiny MLP" : "MLP"} · ${r.params.classical} params` : `MLP on ${nq} features · ${r.params.classical} params`, p: P.classical },
    { key: "ideal", kind: "Quantum · ideal", name: `${nq}-qubit VQC${r.ring === "CZ" ? " (CZ ring)" : ""} · ${r.params.quantum} params · no noise`, p: P.ideal },
    { key: "noisy", kind: "Quantum · noisy", name: `${hwName} · ${shotsTxt}`, p: P.noisy, used: r.model_used.label },
  ];
  if (P.mitigated) {
    cards.push({ key: "mitigated", kind: "Quantum · mitigated", name: `${hwName} · ${MIT_SHORT[r.mitigation.method]}`, p: P.mitigated,
      used: `${r.mitigation.circuit_runs} circuit runs${(r.mitigation.shots_each ?? r.shots) ? ` · ${fmtInt(r.mitigation.shots_total)} shots` : ""}` });
  }

  const truthBox = $("#truth");
  truthBox.innerHTML = "";
  truthBox.className = "truth";
  if (truth != null) {
    truthBox.append(h("span", {}, "True label: "), h("b", {}, prettyClass(cls[truth])), h("span", { class: "pill" }, "from the test set"));
  } else {
    truthBox.append(h("span", {}, "True label: "), h("b", {}, "unknown"), h("span", { class: "pill" }, "your own image — pick a test-set image to check right / wrong"));
  }

  const box = $("#model-cards");
  box.innerHTML = "";
  const chk = state.inputCheck;
  if (predictionWithheld()) {
    box.classList.remove("four");
    const btn = h("button", { class: "btn", onclick: () => { state.showAnyway = true; afterResult(); refreshScaling(); } }, "Show the prediction anyway");
    const card = h("div", { class: "ood-warning", role: "alert" });
    card.innerHTML = WARN_SVG;
    card.append(h("div", {}, h("h4", {}, "Prediction withheld: this image is not like the training data"),
      h("p", {}, chk.message),
      h("p", {}, "The models only know " + (binary ? "breast ultrasound images (normal/benign vs malignant)" : "the nine colorectal tissue types") +
        ". For anything else they would still pick one of those classes, often with high confidence, so no answer is shown."), btn));
    box.append(card);
    $("#verdict").className = "verdict flip";
    $("#verdict").innerHTML = WARN_SVG + "<div><strong>No prediction</strong> for out-of-distribution input. Pick a test-set image or upload an image of the right kind.</div>";
    $("#mitigation-detail").innerHTML = "";
    $("#sweep-legend").innerHTML = "";
    $("#sweep-chart").innerHTML = `<div class="empty small">Withheld for this image.</div>`;
    $("#features").innerHTML = "";
    return;
  }
  if (chk && !chk.in_distribution) {
    const note = h("div", { class: "ood-warning shown", role: "note" });
    note.innerHTML = WARN_SVG;
    note.append(h("p", {}, h("b", {}, "Shown anyway. "), chk.message, " Treat these predictions as unreliable."));
    box.append(note);
  }
  box.classList.toggle("four", cards.length === 4);
  for (const c of cards) {
    const order = c.p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, binary ? 2 : 3);
    const k = argmax(c.p);
    const right = truth != null ? k === truth : null;
    box.append(h("div", { class: "model-card", style: { "--series": css(SERIES[c.key]) } },
      h("div", { class: "kind" }, h("i"), c.kind),
      h("div", { class: "name" }, c.name),
      c.used ? h("div", { class: "used" }, c.used) : null,
      h("div", { class: "pred" }, prettyClass(cls[k])),
      ...order.map(([v, i]) => h("div", { class: "pbar" },
        h("div", { class: "row" }, h("span", {}, prettyClass(cls[i])), h("span", {}, pct(v))),
        h("div", { class: "track" }, h("div", { class: "fill", style: { width: `${v * 100}%` } })))),
      right == null ? null : h("span", { class: `verdict-mark ${right ? "ok" : "bad"}` }, right ? "✓ Correct" : "✗ Wrong")));
  }

  const v = $("#verdict");
  const flipped = pn !== pi;
  v.className = `verdict ${flipped ? "flip" : "ok"}`;
  v.innerHTML = (flipped
    ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>`
    : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/></svg>`) +
    `<div>${flipped ? `<strong>Noise flipped the quantum answer</strong> from ${prettyClass(cls[pi])} to ${prettyClass(cls[pn])}.`
      : `<strong>Quantum answer is stable</strong> on this hardware setting.`}
      The noisy quantum model ${pn === pc ? "agrees" : "<strong>disagrees</strong>"} with the classical model.${mitVerdict(r, pi, pn)}</div>`;
  renderMitigationDetail($("#mitigation-detail"), r, state.mitView);

  // noise sweep
  const sw = r.sweep, focusName = prettyClass(cls[sw.focus]);
  const series = [
    { name: `Quantum: P(${focusName})`, short: "Quantum", color: css(SERIES.ideal), values: sw.quantum },
    { name: `Classical: P(${focusName})`, short: "Classical", color: css(SERIES.classical), values: sw.levels.map(() => sw.classical), dash: true },
  ];
  if (sw.mitigated) {
    series.splice(1, 0, { name: `Mitigated (${MIT_SHORT[r.mitigation.method]}, exact shots)`, short: "Mitigated", color: css(SERIES.mitigated), values: sw.mitigated });
  }
  legend($("#sweep-legend"), series);
  lineChart($("#sweep-chart"), {
    x: sw.levels, series, yDomain: [0, 1], xLabel: "two-qubit gate error (%)", yLabel: `P(${focusName.length > 18 ? "top class" : focusName})`,
    xFmt: (x) => `${x}%`, yFmt: (x) => pct(x, 0), xTicks: [0, 2, 4, 6, 8, 10], vline: Math.min(10, r.noise),
    hlines: [binary ? { y: 0.5, label: "decision threshold" } : { y: 1 / cls.length, label: "random guess" }],
    ariaLabel: "Predicted probability versus gate error",
  });

  // features → angles
  const tbl = h("table", { class: "feature-table" },
    h("thead", {}, h("tr", {}, h("th", {}, "Qubit"), h("th", {}, "Feature z"), h("th", {}, "Angle θ"), h("th", {}, "P(1) after encoding"))));
  const body = h("tbody");
  r.z.forEach((z, q) => {
    const th = r.angles[q];
    body.append(h("tr", {},
      h("td", {}, h("span", { class: "qdot", style: { background: qColor(q) } }), `q${q}`),
      h("td", {}, z.toFixed(3)), h("td", {}, `${th.toFixed(3)} rad · ${deg(th)}`), h("td", {}, pct((1 - Math.cos(th)) / 2, 0))));
  });
  tbl.append(body);
  $("#features-title").textContent = `${r.z.length} features → ${r.z.length} qubit rotations`;
  $("#features").innerHTML = "";
  $("#features").append(tbl);
}

function mitVerdict(r, pi, pn) {
  if (!r.predictions.mitigated) return "";
  const pm = argmax(r.predictions.mitigated), cls = r.classes;
  if (pn !== pi && pm === pi) return ` <strong>Mitigation recovered the noise-free answer</strong> (${prettyClass(cls[pi])}).`;
  if (pn !== pi) return ` Mitigation did not recover the noise-free answer (it says ${prettyClass(cls[pm])}).`;
  if (pm !== pi) return ` <strong>Mitigation changed the answer</strong> to ${prettyClass(cls[pm])}: with finite shots its correction amplifies sampling noise.`;
  return " The mitigated answer agrees.";
}

// ====================================================================== lab
function initLab() {
  $$("#source-switch button").forEach((b) => (b.onclick = () => setSource(b.dataset.src)));
  setSource(state.labSource);
}

function setSource(src) {
  if (src === "image" && !state.result) { toast("Pick an image on the Classify tab first."); src = "preset"; }
  state.labSource = src;
  $$("#source-switch button").forEach((b) => {
    b.classList.toggle("active", b.dataset.src === src);
    if (b.dataset.src === "image") b.disabled = !state.result;
  });
  renderSourcePanel();
  refreshLab(false);
}

function renderSourcePanel() {
  const p = $("#source-panel");
  p.innerHTML = "";
  $$("#source-switch button").forEach((b) => { if (b.dataset.src === "image") b.disabled = !state.result; });
  if (state.labSource === "image" && state.result) {
    const r = state.result, k = argmax(r.predictions.noisy);
    const truth = r.true_label != null ? ` · true label: ${prettyClass(r.classes[r.true_label])}` : "";
    p.append(h("div", { class: "row" },
      h("img", { class: "source-thumb", src: state.imageURL, alt: "Your image" }),
      h("div", {}, h("b", {}, `${TASK_TITLES[r.task]} image`),
        h("div", { class: "small muted" }, r.trace
          ? `Trained circuit (${r.classes.length === 2 ? "measures q0" : "measures all 6 qubits"}, ${r.model_used.label}) · prediction: ${prettyClass(r.classes[k])}${truth}`
          : `Showing the 6-qubit CNOT demo circuit for this image (Classify is set to ${r.qubits} qubits · ${r.ring} ring; the Lab only animates the demo circuit)${truth}`)),
      h("div", { style: { flex: 1 } }),
      h("button", { class: "btn", onclick: () => { location.hash = "classify"; } }, "Change image")));
  } else if (state.labSource === "sliders") {
    const tasks = h("div", { class: "segmented" }, ...state.meta.tasks.map((t) =>
      h("button", { class: t.key === state.sliderTask ? "active" : "", onclick: () => { state.sliderTask = t.key; renderSourcePanel(); refreshLab(true); } }, `${TASK_TITLES[t.key]} circuit`)));
    const grid = h("div", { class: "zsliders" });
    state.z.forEach((z, q) => {
      const out = h("output", {}, z.toFixed(1));
      const inp = h("input", { type: "range", min: -3, max: 3, step: 0.1, value: z });
      setRangeFill(inp);
      inp.addEventListener("input", () => { state.z[q] = Number(inp.value); out.textContent = state.z[q].toFixed(1); setRangeFill(inp); debouncedLab(); });
      grid.append(h("div", { class: "field", style: { marginTop: "6px" } },
        h("div", { class: "field-row" }, h("span", {}, h("span", { class: "qdot", style: { background: qColor(q) } }), `Feature z${q} → q${q}`), out), inp));
    });
    p.append(h("div", { class: "row" }, h("div", {}, h("b", {}, "Feature sliders"),
      h("div", { class: "small muted" }, "Set the 6 features by hand and watch the trained circuit respond live (the step you're on is kept).")), h("div", { style: { flex: 1 } }), tasks), grid);
  } else {
    const grid = h("div", { class: "preset-grid" });
    for (const pr of PRESETS) {
      grid.append(h("button", { class: `preset ${pr.id === state.preset ? "active" : ""}`, onclick: () => { state.preset = pr.id; renderSourcePanel(); refreshLab(false); } },
        h("b", {}, pr.name), h("span", {}, pr.blurb)));
    }
    p.append(h("div", { class: "field-row", style: { marginBottom: "8px" } }, h("b", {}, "Teaching presets"), h("span", { class: "hint" }, "start here if you're new to qubits — then try “Your image”")), grid);
  }
}

const debouncedLab = debounce(() => refreshLab(true), 160);

async function refreshLab(keepStep) {
  const ctxBase = { noise: state.hw.noise, readout: state.hw.readout };
  try {
    if (state.labSource === "image" && state.result) {
      await loadImageTrace(keepStep);
    } else if (state.labSource === "sliders") {
      const r = await api.run(state.sliderTask, state.z, { ...hwParams(), mitigation: "none" });
      lab.load(r.trace, { ...ctxBase, kind: "model", classes: r.classes, z: r.z }, { keepStep });
    } else {
      const pr = PRESETS.find((x) => x.id === state.preset) || PRESETS[0];
      const cols = pr.columns.map((c) => ({ label: c.label, kind: "custom", gates: c.gates }));
      const tr = await api.simulate(pr.n, cols, hwParams());
      tr.columns = pr.columns;
      lab.load(tr, { ...ctxBase, kind: "preset" }, { keepStep });
    }
  } catch (e) { toast(e.message, true); }
}

async function loadImageTrace(keepStep) {
  // the Lab animates the 6-qubit demo circuit; if Classify uses another circuit size, fetch the demo model's trace separately
  const r = state.result, hw = state.hw;
  const stale = (x) => !x || !x.trace || x.task !== r.task || x.noise !== hw.noise || x.shots !== hw.shots || x.readout !== hw.readout || x.p1 !== hw.p1 ||
    x.model_used.kind !== (hw.model === "aware" && hw.noise > 0 ? "aware" : "ideal");
  let rr = r.trace ? r : state.labResult;
  if (stale(rr) || (rr !== r && rr.zsrc !== r.z6)) {
    rr = await api.run(r.task, r.z6 || r.z, { ...hwParams(), qubits: 6, ring: "CNOT", mitigation: "none" }, r.true_label);
    rr.zsrc = r.z6;
    if (r.trace) state.result = rr; else state.labResult = rr;
  }
  lab.load(rr.trace, { noise: hw.noise, readout: hw.readout, kind: "model", classes: rr.classes, z: rr.z }, { keepStep });
}

// ====================================================================== results
function renderResults() {
  if (!state.meta) return;
  const body = $("#results-body");
  body.innerHTML = "";
  for (const t of state.meta.tasks) {
    const names = Object.keys(t.metrics);
    const [cName, qName] = names;
    const mc = t.metrics[cName], mq = t.metrics[qName];
    const aucKey = t.binary ? "auc" : "macro_auc";
    const card = h("div", { class: "card" });
    card.append(h("div", { class: "card-head" },
      h("h3", {}, `${TASK_TITLES[t.key]} · ${TASK_SUB[t.key]}`),
      h("span", { class: "sub" }, `trained on ${fmtInt(t.sizes.train)} · validated on ${fmtInt(t.sizes.val)} · tested on ${fmtInt(t.sizes.test)} images`)));
    const tiles = h("div", { class: "tiles" });
    for (const [label, val, key] of [["Classical accuracy", mc.accuracy, "classical"], ["Quantum accuracy", mq.accuracy, "ideal"],
      [`Classical ${t.binary ? "AUC" : "macro-AUC"}`, mc[aucKey], "classical"], [`Quantum ${t.binary ? "AUC" : "macro-AUC"}`, mq[aucKey], "ideal"]]) {
      tiles.append(h("div", { class: "tile", style: { "--series": css(SERIES[key]) } },
        h("div", { class: "label" }, h("i"), label), h("div", { class: "value" }, pct(val))));
    }
    card.append(tiles);

    const cols = Object.keys(mc);
    const tbl = h("table", { class: "data-table" });
    tbl.append(h("thead", {}, h("tr", {}, h("th", {}, "Model"), h("th", {}, "Params"), ...cols.map((c) => h("th", {}, c.replace("_", " "))))));
    const tb = h("tbody");
    for (const name of names) {
      tb.append(h("tr", {}, h("td", {}, name), h("td", {}, String(t.params[name] ?? "")),
        ...cols.map((c) => h("td", { class: t.metrics[name][c] >= Math.max(...names.map((n) => t.metrics[n][c])) ? "best" : "" }, t.metrics[name][c].toFixed(3)))));
    }
    tbl.append(tb);
    card.append(h("div", { class: "field-row", style: { marginBottom: "8px" } }, h("b", {}, "All metrics (test set, ideal simulator, exact)")),
      h("div", { style: { overflowX: "auto" } }, tbl));
    body.append(card);
    if (t.study) renderStudy(card, t, state.meta.devices);
    if (t.mitigation_study) renderMitigationStudy(card, t, state.meta.devices);
  }
  renderScalingResults(body, state.meta.tasks);
  $("#results-intro").textContent = "Held-out test images. Breast models: best of 5 training seeds by validation loss. The notebooks report multi-seed averages with confidence intervals.";
}

// ====================================================================== learn
function renderLearn() {
  const body = $("#learn-body");
  body.innerHTML = "";
  const flow = [
    ["01", "Image", "A breast ultrasound or a colour tissue patch."],
    ["02", "ResNet18", "A frozen, pre-trained network turns the image into 512 numbers."],
    ["03", "PCA → 6 features", "Scale, compress to the 6 most informative directions, scale again."],
    ["04", "6-qubit circuit", "Encode → 2 trainable layers (RY, RZ, CNOT ring) → measure ⟨Z⟩.", true],
    ["05", "Prediction", "A tiny readout turns ⟨Z⟩ into class probabilities."],
  ];
  body.append(h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, "The pipeline")),
    h("div", { class: "flow" }, ...flow.map(([n, t, d, q]) => h("div", { class: `node ${q ? "q" : ""}` }, h("div", { class: "n" }, n), h("h4", {}, t), h("p", {}, d))))));

  const mapSteps = [
    "<b>Standardise the 512 features:</b> x̃ⱼ = (xⱼ − μⱼ) / σⱼ, using training-set means and standard deviations, so no ResNet feature dominates just because of its scale.",
    "<b>PCA, 512 → 6:</b> find the 6 directions in feature space along which training images vary most (eigenvectors of the covariance matrix). Each image becomes 6 scores pₖ = vₖ · x̃: its position along those directions. The 6 scores are uncorrelated.",
    "<b>Standardise again:</b> zₖ = pₖ / √λₖ, so every component has variance 1. Without this, PC1 (spread ≈ 8) would push tanh to its limit, and 65% of angles would end up near ±90°.",
    "<b>Angle:</b> θₖ = (π/2)·tanh(zₖ), applied as RY(θₖ) on qubit k−1. An average image (z = 0) leaves the qubit at |0⟩. The range is limited to ±90°, because +180° and −180° would give the same state.",
  ];
  const varTbl = h("table", { class: "data-table" },
    h("thead", {}, h("tr", {}, h("th", {}, "Variance kept"), ...["q0 ← PC1", "q1 ← PC2", "q2 ← PC3", "q3 ← PC4", "q4 ← PC5", "q5 ← PC6", "Total"].map((c) => h("th", {}, c)))),
    h("tbody", {},
      h("tr", {}, h("td", {}, "BreastMNIST"), ...["12.1%", "7.6%", "4.9%", "4.4%", "3.2%", "2.9%", "35.1%"].map((v) => h("td", {}, v))),
      h("tr", {}, h("td", {}, "PathMNIST"), ...["18.3%", "6.7%", "4.5%", "4.0%", "3.2%", "2.5%", "39.3%"].map((v) => h("td", {}, v)))));
  body.append(h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, "From 512 features to 6 qubit angles"),
    h("span", { class: "sub" }, "1 PCA component = 1 qubit · fitted on training images only")),
    h("ol", { class: "learn-steps" }, ...mapSteps.map((st) => h("li", { html: st }))),
    h("div", { style: { overflowX: "auto", marginTop: "12px" } }, varTbl),
    h("p", { class: "muted", style: { marginTop: "8px" } }, "Six components keep about a third of the information in the 512 features; the rest is dropped before the circuit sees the image. The classical MLP receives the same 6 numbers, so the comparison is fair. More qubits = more components kept (see Results → More qubits).")));

  const steps = [
    "<b>Start:</b> 6 qubits, all in |0⟩ (every Bloch arrow points up).",
    "<b>Angle encoding:</b> feature zᵢ becomes the angle θᵢ = (π/2)·tanh(zᵢ), and RY(θᵢ) tilts qubit i. Big feature → big tilt.",
    "<b>Trainable rotations:</b> each layer applies RY(w) and RZ(φ) to every qubit. These 24 angles are the weights that training learns.",
    "<b>Entangling ring:</b> CNOT q0→q1→…→q5→q0 links neighbours so every feature can affect every qubit — like connections between neurons.",
    "<b>Measure:</b> qubit 0 (binary task) or all 6 (9-class task) is read many times (shots); the average gives ⟨Z⟩ between −1 and +1.",
    "<b>Readout:</b> binary: P(malignant) = σ(scale·⟨Z₀⟩ + bias). 9-class: the 6 ⟨Z⟩ values → linear layer → softmax.",
    "<b>Noise:</b> on real hardware every gate can fail and measurements can be misread. Gate noise and readout error shrink ⟨Z⟩ toward 0 — the prediction drifts toward a coin flip. Noise-aware training learns weights that cope with it.",
    "<b>Error mitigation:</b> readout-error mitigation undoes misreads using calibration circuits; zero-noise extrapolation runs the circuit at 1×, 3×, 5× noise and extrapolates back to 0. Both cost extra shots. Results → Error mitigation shows when they help.",
  ];
  body.append(h("div", { class: "grid grid-2" },
    h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, "Inside the circuit, step by step")),
      h("ol", { class: "learn-steps" }, ...steps.map((st) => h("li", { html: st })))),
    h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, "Try it yourself")),
      h("p", { class: "muted", style: { marginBottom: "12px" } }, "Each preset is a tiny circuit that shows one idea. Then open your own image in the lab to see the full classifier."),
      h("div", { class: "preset-grid" }, ...PRESETS.map((pr) => h("button", { class: "preset", onclick: () => { location.hash = `lab?preset=${pr.id}`; } }, h("b", {}, pr.name), h("span", {}, pr.blurb)))))));

  body.append(h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, "Key terms")),
    h("div", { class: "glossary" }, ...Object.entries(TERMS).map(([k, v]) => h("div", { class: "gloss" }, h("h4", {}, k), h("p", {}, v))))));
}

boot();
