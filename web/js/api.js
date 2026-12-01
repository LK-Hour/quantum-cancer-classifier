async function json(res) {
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : (body.detail || []).map((d) => d.msg || d).join("; ");
    } catch (e) { /* keep statusText */ }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json();
}

const post = (url, body) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(json);

// hw = { noise, p1, readout, shots, model, qubits, ring, mitigation }  (noise, p1, readout in %)
export const api = {
  meta: () => fetch("/api/meta").then(json),
  samples: (task, n, cls, seed) =>
    fetch(`/api/samples?task=${task}&n=${n}&seed=${seed}${cls === "" || cls == null ? "" : `&cls=${cls}`}`).then(json),
  classify(blob, task, hw) {
    const fd = new FormData();
    fd.append("file", blob, blob.name || "image.png");
    fd.append("task", task);
    for (const k of ["noise", "readout", "shots", "model", "qubits", "ring", "mitigation"]) fd.append(k, String(hw[k] ?? "none"));
    if (hw.p1 != null) fd.append("p1", String(hw.p1));
    return fetch("/api/classify", { method: "POST", body: fd }).then(json);
  },
  classifyTest: (task, id, hw) => post("/api/classify-test", { task, id, ...hw }),
  run: (task, z, hw, trueLabel) => post("/api/run", { task, z, true_label: trueLabel ?? null, ...hw }),
  runX: (task, x, hw, trueLabel) => post("/api/run", { task, x, true_label: trueLabel ?? null, ...hw }),
  scaling: (task, x, hw) => post("/api/scaling", { task, x, ...hw }),
  simulate: (n, columns, hw) => post("/api/simulate", { n, columns, ...hw }),
};
