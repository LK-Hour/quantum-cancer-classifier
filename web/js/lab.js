// Circuit Lab: plays a simulated trace step by step with animated Bloch spheres, entanglement web,
// outcome histogram and a measurement/readout panel.
import { $, h, qColor, clamp, lerp, easeInOut, deg, pct, fmtInt, attachTip, prettyClass } from "./util.js";
import { BlochSphere, redrawAll, rotate } from "./bloch.js";
import { renderCircuit } from "./circuit.js";
import { Histogram, EntanglementWeb } from "./charts.js";
import { explainStep, TERMS } from "./explain.js";

const SQ = Math.SQRT1_2;
const GATE_AXIS = { RY: [0, 1, 0], RZ: [0, 0, 1], X: [1, 0, 0], H: [SQ, 0, SQ] };
const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';
const ICON_EYE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';

const copySnap = (s) => ({ bloch: s.bloch.map((b) => b.slice()), entropy: s.entropy.slice(), links: s.links.map((l) => l.slice()), probs: s.probs.slice(), purity: s.purity });

export class Lab {
  constructor() {
    this.trace = null; this.ctx = {}; this.step = 0; this.disp = null;
    this.playing = false; this.speed = 1; this.spheres = [];
    this.hist = new Histogram($("#hist"));
    this.web = new EntanglementWeb($("#web"));
    this.$scrub = $("#t-scrub");
    $("#t-first").onclick = () => { this.pause(); this.goto(0); };
    $("#t-prev").onclick = () => { this.pause(); this.goto(this.step - 1); };
    $("#t-next").onclick = () => { this.pause(); this.goto(this.step + 1); };
    $("#t-last").onclick = () => { this.pause(); this.goto(this.C + 1); };
    $("#t-play").onclick = () => (this.playing ? this.pause() : this.play());
    $("#t-speed").onchange = (e) => { this.speed = Number(e.target.value); };
    this.$scrub.oninput = () => { this.pause(); this.goto(Number(this.$scrub.value), { duration: 260 }); };
    document.addEventListener("keydown", (e) => {
      if (!$("#view-lab").classList.contains("active") || !this.trace) return;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) && document.activeElement.type !== "range") return;
      if (e.key === "ArrowRight") { e.preventDefault(); this.pause(); this.goto(this.step + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); this.pause(); this.goto(this.step - 1); }
      else if (e.key === " ") { e.preventDefault(); this.playing ? this.pause() : this.play(); }
    });
  }

  get C() { return this.trace ? this.trace.columns.length : 0; }
  snap(step) { return this.trace.steps[Math.min(step, this.C)]; }

  // ------------------------------------------------------------------ loading
  load(trace, ctx = {}, { keepStep = false } = {}) {
    const same = this.trace && this.trace.n === trace.n && this.C === trace.columns.length;
    const prevDisp = this.disp;
    this.trace = trace;
    this.ctx = ctx;
    if (!same || !this.spheres.length) this._buildSpheres(trace.n);
    if (!same || this.web.n !== trace.n) this.web.build(trace.n);
    this.circuit = renderCircuit($("#circuit"), trace, (st) => { this.pause(); this.goto(st); });
    this.$scrub.max = this.C + 1;
    $("#hist-sub").textContent = `${2 ** trace.n} bitstrings`;
    const target = keepStep && same ? clamp(this.step, 0, this.C + 1) : 0;
    if (!(keepStep && same)) { this.pause(); this.spheres.forEach((s) => s.clearTrail()); }
    this.step = target;
    if (prevDisp && same) {
      this._animate(prevDisp, copySnap(this.snap(target)), null, 420);
    } else {
      this.disp = copySnap(this.snap(target));
      this._draw();
    }
    this._arrive(false);
  }

  _buildSpheres(n) {
    this.spheres.forEach((s) => s.destroy());
    const grid = $("#blochs");
    grid.innerHTML = "";
    grid.className = `bloch-grid n${n}${n > 6 ? " many" : ""}`;
    this.cards = [];
    this.spheres = [...Array(n).keys()].map((q) => {
      const canvas = h("canvas", { "aria-label": `Bloch sphere of qubit ${q}` });
      const badge = h("span", { class: "badge hidden" });
      const stats = h("div", { class: "bf" });
      const card = h("div", { class: "bloch-card" },
        h("div", { class: "bh" }, h("span", { class: "qname" }, h("span", { class: "qdot", style: { background: qColor(q) } }), `q${q}`), badge),
        canvas, stats);
      grid.append(card);
      this.cards.push({ card, badge, stats });
      return new BlochSphere(canvas, q, qColor(q));
    });
  }

  // ------------------------------------------------------------------ playback
  play() {
    if (!this.trace) return;
    if (this.step >= this.C + 1) this.goto(0, { duration: 300 });
    this.playing = true;
    $("#t-play").innerHTML = ICON_PAUSE;
    this._schedule(450);
  }

  pause() {
    this.playing = false;
    clearTimeout(this._timer);
    $("#t-play").innerHTML = ICON_PLAY;
  }

  _schedule(ms) {
    clearTimeout(this._timer);
    this._timer = setTimeout(() => {
      if (!this.playing) return;
      if (this.step >= this.C + 1) { this.pause(); return; }
      this.goto(this.step + 1);
    }, ms / this.speed);
  }

  goto(step, { duration } = {}) {
    if (!this.trace) return;
    step = clamp(step, 0, this.C + 1);
    const forwardOne = step === this.step + 1 && step <= this.C;
    const col = forwardOne ? this.trace.columns[step - 1] : null;
    const from = this.disp ? copySnap(this.disp) : copySnap(this.snap(this.step));
    this.step = step;
    this._highlight(col);
    this._arrive(true);
    const dur = duration ?? (forwardOne ? 900 : 420) / this.speed;
    this._animate(from, copySnap(this.snap(step)), col, dur, () => {
      if (this.playing) this._schedule(step === this.C + 1 ? 400 : 1300);
    });
  }

  // ------------------------------------------------------------------ animation
  _animate(from, to, col, dur, done) {
    cancelAnimationFrame(this._raf);
    const rot = {};
    if (col) for (const g of col.gates) {
      if (g.q.length === 1 && GATE_AXIS[g.g]) rot[g.q[0]] = { axis: GATE_AXIS[g.g], angle: g.theta ?? Math.PI };
    }
    const t0 = performance.now();
    const frame = (now) => {
      const t = dur <= 0 ? 1 : clamp((now - t0) / dur, 0, 1), e = easeInOut(t);
      const bloch = from.bloch.map((v0, q) => {
        const v1 = to.bloch[q];
        if (rot[q]) {
          const r = rotate(v0, rot[q].axis, rot[q].angle * e), rEnd = rotate(v0, rot[q].axis, rot[q].angle);
          return [0, 1, 2].map((k) => r[k] + (v1[k] - rEnd[k]) * e);
        }
        return [0, 1, 2].map((k) => lerp(v0[k], v1[k], e));
      });
      this.disp = {
        bloch,
        entropy: from.entropy.map((v, i) => lerp(v, to.entropy[i], e)),
        links: from.links.map((l, i) => [l[0], l[1], lerp(l[2], to.links[i][2], e)]),
        probs: from.probs.map((v, i) => lerp(v, to.probs[i], e)),
        purity: lerp(from.purity, to.purity, e),
      };
      this._draw();
      if (t < 1) this._raf = requestAnimationFrame(frame);
      else { this.disp = to; this._draw(); done && done(); }
    };
    this._raf = requestAnimationFrame(frame);
  }

  _draw() {
    const d = this.disp;
    this.spheres.forEach((s, q) => { s.set(d.bloch[q]); });
    redrawAll();
    this.cards.forEach(({ stats }, q) => {
      const b = d.bloch[q], len = Math.hypot(...b);
      stats.innerHTML = `<span>P(1) <b>${pct((1 - b[2]) / 2, 0)}</b></span><span>|r| <b>${len.toFixed(2)}</b></span>` +
        `<span style="grid-column:1/-1">entanglement <b>${d.entropy[q].toFixed(2)}</b> bit<div class="meterbar"><i style="width:${Math.min(100, d.entropy[q] * 100)}%"></i></div></span>`;
    });
    this.web.set(d.entropy, d.links);
    this.hist.set(d.probs, this.trace.n);
    this.hist.draw();
  }

  _highlight(col) {
    this.cards.forEach(({ card, badge }, q) => { card.classList.remove("active"); badge.classList.add("hidden"); this.spheres[q].axis = null; });
    const c = col || (this.step > 0 && this.step <= this.C ? this.trace.columns[this.step - 1] : null);
    if (!c) return;
    for (const g of c.gates) {
      if (g.q.length === 1) {
        const q = g.q[0];
        this.cards[q].card.classList.add("active");
        this.cards[q].badge.textContent = g.theta != null ? `${g.g} ${deg(g.theta)}` : g.g;
        this.cards[q].badge.classList.remove("hidden");
        this.spheres[q].axis = GATE_AXIS[g.g] || null;
      } else {
        const [ct, tg] = g.q;
        for (const [q, label] of [[ct, "control"], [tg, "target"]]) {
          this.cards[q].card.classList.add("active");
          this.cards[q].badge.textContent = label;
          this.cards[q].badge.classList.remove("hidden");
        }
      }
    }
  }

  // ------------------------------------------------------------------ per-step panels
  _arrive(fromNav) {
    this._highlight(null);
    this.circuit.setStep(this.step);
    this.$scrub.value = this.step;
    this.$scrub.style.setProperty("--fill", `${(this.step / (this.C + 1)) * 100}%`);
    const col = this.step > 0 && this.step <= this.C ? this.trace.columns[this.step - 1] : null;
    const name = this.step === 0 ? "Initial state" : this.step === this.C + 1 ? "Measurement" : col.label || col.gates.map((g) => g.g).join(" ");
    $("#t-label").innerHTML = `Step <b>${this.step}</b> / ${this.C + 1}: ${name}`;
    this._explain();
    this._measure(this.step === this.C + 1 && fromNav);
  }

  _explain() {
    const ex = explainStep(this.trace, this.step, this.ctx);
    const el = $("#explain");
    el.innerHTML = "";
    el.append(h("div", { class: "kicker" }, ex.kicker), h("h4", {}, ex.title), h("div", { class: "body", html: ex.body }));
    if (ex.terms && ex.terms.length) {
      const terms = h("div", { class: "terms" });
      for (const t of ex.terms) {
        const chip = h("span", { class: "term", tabindex: 0 }, t);
        attachTip(chip, `<div class="tt-title">${t}</div>${TERMS[t] || ""}`);
        terms.append(chip);
      }
      el.append(terms);
    }
    if (ex.watch) el.append(h("div", { class: "watch", html: `${ICON_EYE}<span>${ex.watch}</span>` }));
  }

  _measure(animate) {
    const el = $("#measure");
    const tr = this.trace, m = tr.measurement, n = tr.n;
    const measured = tr.measured || [...Array(n).keys()];
    const final = this.step === this.C + 1;
    $("#measure-sub").textContent = final ? (m.shots ? `${fmtInt(m.shots)} shots` : "exact (no shot noise)") : "reached at the last step";
    clearInterval(this._shotTimer);
    el.innerHTML = "";
    if (!final) {
      el.append(h("div", { class: "empty small" },
        `Play to the end (or press ⏭) to measure ${measured.length === n ? "all qubits" : measured.map((q) => "q" + q).join(", ")}${m.shots ? ` with ${fmtInt(m.shots)} shots` : ""}.`));
      return;
    }
    const left = h("div");
    const stream = h("div", { class: "shot-stream" });
    const rows = h("div");
    const counter = h("div", { class: "small muted", style: { marginTop: "10px" } });
    if (m.shots) left.append(h("div", { class: "field-row", style: { marginBottom: "8px" } }, h("span", {}, "Shots (first few bitstrings)"), counter), stream);
    left.append(h("div", { class: "field-row", style: { marginTop: "12px" } }, h("span", {}, "Fraction of 1s per qubit"), h("span", { class: "hint" }, "tick = exact P(1)")), rows);
    const bars = measured.map((q) => {
      const exact = (1 - (m.meas_z || m.exact_z)[q]) / 2;
      const one = h("div", { class: "one", style: { width: "0%", background: qColor(q) } });
      const val = h("span", { class: "mono" });
      rows.append(h("div", { class: "qcount" }, h("span", {}, h("span", { class: "qdot", style: { background: qColor(q) } }), `q${q}`),
        h("div", { class: "bar" }, one, h("div", { class: "exact", style: { left: `${exact * 100}%` } })), val));
      return { q, one, val, exact };
    });

    const right = h("div");
    if (m.readout) right.append(h("div", { class: "hint", style: { marginBottom: "10px" } },
      `Readout error ${+(m.readout * 100).toFixed(2)}%: ${m.shots ? `${fmtInt(m.flipped_bits)} of ${fmtInt(m.shots * n)} measured bits flipped; ` : ""}⟨Z⟩ is shrunk by ×${(1 - 2 * m.readout).toFixed(3)}.`));
    this._readout(right);
    el.append(h("div", { class: "measure-grid" }, left, right));

    const finish = () => {
      bars.forEach((b) => {
        const f = m.shots ? m.ones[b.q] / m.shots : b.exact;
        b.one.style.width = `${f * 100}%`;
        const z = m.shots ? m.est_z[b.q] : (m.meas_z || m.exact_z)[b.q];
        b.val.textContent = `⟨Z⟩ ${z >= 0 ? "+" : ""}${z.toFixed(3)}`;
      });
      if (m.shots) counter.textContent = `${fmtInt(m.shots)} / ${fmtInt(m.shots)}`;
    };
    if (!m.shots || !animate) {
      if (m.shots) m.samples.forEach((sm) => stream.append(this._shotChip(sm, measured)));
      finish();
      return;
    }
    let k = 0;
    const total = m.samples.length;
    this._shotTimer = setInterval(() => {
      if (k < total) stream.append(this._shotChip(m.samples[k], measured));
      k++;
      const f = Math.min(1, k / total);
      counter.textContent = `${fmtInt(Math.round(f * m.shots))} / ${fmtInt(m.shots)}`;
      bars.forEach((b) => {
        const est = m.ones[b.q] / m.shots;
        b.one.style.width = `${est * f * 100}%`;
      });
      if (k >= total) { clearInterval(this._shotTimer); finish(); }
    }, 45);
  }

  _shotChip(bits, measured) {
    const html = [...bits].map((c, i) => (measured.includes(i) && measured.length < bits.length ? `<b>${c}</b>` : c)).join("");
    return h("span", { class: "shot", html });
  }

  _readout(el) {
    const tr = this.trace, ro = tr.readout, ctx = this.ctx;
    if (!ro) {
      const top = tr.steps[this.C].probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 4).filter((t) => t[0] > 0.005);
      el.append(h("div", { class: "equation" },
        h("div", { class: "small muted" }, "Most likely outcomes"),
        ...top.map(([p, i]) => h("div", { class: "eq" }, `|${i.toString(2).padStart(tr.n, "0")}⟩  `, h("em", {}, pct(p))))));
      return;
    }
    const zs = ro.ez;
    const src = tr.measurement.shots ? `${fmtInt(tr.measurement.shots)} shots` : "exact";
    if (ro.type === "binary") {
      const pred = ro.probs[1] >= 0.5 ? ctx.classes[1] : ctx.classes[0];
      el.append(h("div", { class: "equation" },
        h("div", { class: "small muted" }, "Readout: one measured number → probability"),
        h("div", { class: "eq", html: `⟨Z₀⟩ = <em>${zs[0].toFixed(3)}</em> <span class="muted">(${src}; exact ${ro.ez_exact[0].toFixed(3)})</span>` }),
        h("div", { class: "eq", html: `logit = scale*⟨Z₀⟩ + bias = ${ro.scale.toFixed(2)} × ${zs[0].toFixed(3)} ${ro.bias >= 0 ? "+" : "−"} ${Math.abs(ro.bias).toFixed(2)} = <em>${ro.logit.toFixed(3)}</em>` }),
        h("div", { class: "eq", html: `P(${ctx.classes[1]}) = σ(logit) = <em>${pct(ro.probs[1])}</em>` }),
        h("div", { class: "result" }, `→ ${prettyClass(pred)}`)));
    } else {
      const top = ro.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
      el.append(h("div", { class: "equation" },
        h("div", { class: "small muted" }, `Readout: ${zs.length} measured numbers → linear layer (${zs.length}→${ro.probs.length}) → softmax`),
        h("div", { class: "eq", html: `⟨Z⟩ = [${zs.map((v) => v.toFixed(2)).join(", ")}] <span class="muted">(${src})</span>` }),
        ...top.map(([p, i]) => h("div", { class: "eq", html: `${prettyClass(ctx.classes[i])}: <em>${pct(p)}</em>` })),
        h("div", { class: "result" }, `→ ${prettyClass(ctx.classes[top[0][1]])}`)));
    }
  }
}
