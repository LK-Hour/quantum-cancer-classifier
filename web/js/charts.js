import { s, css, fitCanvas, showTip, hideTip, qColor, pct } from "./util.js";

// ---------------------------------------------------------------- line chart (SVG, hover crosshair)
// cfg: { x: [...], series: [{ name, color, values, dash }], yDomain, xLabel, yLabel, xFmt, yFmt, vline, hlines: [{ y, label }] }
export function lineChart(container, cfg) {
  const draw = () => {
    const W = Math.max(280, container.clientWidth), H = cfg.height || 250;
    const m = { l: cfg.yLabel ? 62 : 46, r: 92, t: 12, b: 40 };
    const [x0, x1] = [cfg.x[0], cfg.x[cfg.x.length - 1]];
    const [y0, y1] = cfg.yDomain || [0, 1];
    const xs = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
    const ys = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
    const yFmt = cfg.yFmt || ((v) => v.toFixed(2));
    const xFmt = cfg.xFmt || ((v) => v);
    const svg = s("svg", { class: "chart", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.ariaLabel || "" });

    for (let i = 0; i <= 4; i++) {
      const v = y0 + ((y1 - y0) * i) / 4;
      svg.append(s("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }));
      svg.append(s("text", { x: m.l - 8, y: ys(v) + 4, "text-anchor": "end", text: yFmt(v) }));
    }
    const ticks = cfg.xTicks || cfg.x.filter((_, i) => i % Math.ceil(cfg.x.length / 6) === 0);
    for (const v of ticks) svg.append(s("text", { x: xs(v), y: H - m.b + 18, "text-anchor": "middle", text: xFmt(v) }));
    if (cfg.xLabel) svg.append(s("text", { class: "axis-title", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", text: cfg.xLabel }));
    if (cfg.yLabel) svg.append(s("text", { class: "axis-title", x: 12, y: m.t + (H - m.t - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + (H - m.t - m.b) / 2})`, text: cfg.yLabel }));

    for (const hl of cfg.hlines || []) {
      svg.append(s("line", { class: "refline", x1: m.l, x2: W - m.r, y1: ys(hl.y), y2: ys(hl.y) }));
      svg.append(s("text", { x: W - m.r - 4, y: ys(hl.y) - 5, "text-anchor": "end", text: hl.label }));
    }
    if (cfg.vline != null) {
      svg.append(s("line", { x1: xs(cfg.vline), x2: xs(cfg.vline), y1: m.t, y2: H - m.b, stroke: css("--accent"), "stroke-width": 1.5, opacity: 0.7 }));
    }

    const ends = [];
    for (const se of cfg.series) {
      const d = se.values.map((v, i) => `${i ? "L" : "M"}${xs(cfg.x[i]).toFixed(1)} ${ys(v).toFixed(1)}`).join(" ");
      svg.append(s("path", { d, fill: "none", stroke: se.color, "stroke-width": 2, "stroke-dasharray": se.dash ? "6 4" : null, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      ends.push({ y: ys(se.values[se.values.length - 1]), se });
    }
    // direct end labels, nudged apart
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    for (const e of ends) {
      svg.append(s("circle", { cx: W - m.r + 8, cy: e.y, r: 3.5, fill: e.se.color }));
      svg.append(s("text", { class: "endlabel", x: W - m.r + 15, y: e.y + 4, text: e.se.short || e.se.name }));
    }

    // hover layer
    const cross = s("line", { y1: m.t, y2: H - m.b, stroke: css("--text-2"), "stroke-width": 1, opacity: 0 });
    svg.append(cross);
    const dots = cfg.series.map((se) => { const c = s("circle", { r: 4.5, fill: se.color, stroke: css("--surface-solid"), "stroke-width": 2, opacity: 0 }); svg.append(c); return c; });
    const hit = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.append(hit);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      let best = 0;
      cfg.x.forEach((v, i) => { if (Math.abs(xs(v) - px) < Math.abs(xs(cfg.x[best]) - px)) best = i; });
      const X = xs(cfg.x[best]);
      cross.setAttribute("x1", X); cross.setAttribute("x2", X); cross.setAttribute("opacity", 0.5);
      dots.forEach((d, k) => { d.setAttribute("cx", X); d.setAttribute("cy", ys(cfg.series[k].values[best])); d.setAttribute("opacity", 1); });
      showTip(e.clientX, e.clientY, `<div class="tt-title">${cfg.xLabel ? cfg.xLabel.replace(/\s*\(.*\)/, "") + ": " : ""}${xFmt(cfg.x[best])}</div>` +
        cfg.series.map((se) => `<div class="tt-row"><span><i style="--c:${se.color}"></i>${se.name}</span><b>${yFmt(se.values[best])}</b></div>`).join(""));
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); hideTip(); });

    container.innerHTML = "";
    container.append(svg);
  };
  draw();
  if (container._ro) container._ro.disconnect();
  let lastW = container.clientWidth;
  container._ro = new ResizeObserver(() => { if (Math.abs(container.clientWidth - lastW) > 4) { lastW = container.clientWidth; draw(); } });
  container._ro.observe(container);
}

export function legend(el, items) {
  el.innerHTML = items.map((it) => `<span><i class="${it.dash ? "dash" : ""}" style="--c:${it.color}"></i>${it.name}</span>`).join("");
}

// ---------------------------------------------------------------- outcome histogram (canvas)
export class Histogram {
  constructor(canvas) {
    this.canvas = canvas;
    this.probs = [1];
    this.n = 1;
    canvas.addEventListener("mousemove", (e) => this._hover(e));
    canvas.addEventListener("mouseleave", () => { this.hover = -1; hideTip(); this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  set(probs, n) { this.probs = probs; this.n = n; }

  _geom() {
    const r = this.canvas.getBoundingClientRect();
    const m = { l: 34, r: 8, t: 26, b: 22 };
    const N = this.probs.length;
    const bw = (r.width - m.l - m.r) / N;
    return { r, m, N, bw };
  }

  _hover(e) {
    const { r, m, N, bw } = this._geom();
    const i = Math.floor((e.clientX - r.left - m.l) / bw);
    if (i < 0 || i >= N) { this.hover = -1; hideTip(); this.draw(); return; }
    this.hover = i;
    this.draw();
    showTip(e.clientX, e.clientY, `<div class="tt-title">|${i.toString(2).padStart(this.n, "0")}⟩</div><div class="tt-row"><span>probability</span><b>${pct(this.probs[i], 2)}</b></div>`);
  }

  draw() {
    const { ctx, w, h } = fitCanvas(this.canvas);
    if (w < 10) return;
    const { m, N, bw } = this._geom();
    ctx.clearRect(0, 0, w, h);
    const max = Math.max(0.25, ...this.probs);
    const ys = (v) => h - m.b - (v / max) * (h - m.t - m.b);
    ctx.font = `11px ${css("--font")}`;
    ctx.fillStyle = css("--muted");
    ctx.strokeStyle = css("--grid");
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const v of [0, max / 2, max]) {
      ctx.beginPath(); ctx.moveTo(m.l, ys(v)); ctx.lineTo(w - m.r, ys(v)); ctx.stroke();
      ctx.fillText(`${Math.round(v * 100)}%`, m.l - 6, ys(v));
    }
    const gap = N > 32 ? 1 : 2;
    const accent = css("--accent");
    this.probs.forEach((p, i) => {
      const x = m.l + i * bw + gap / 2, bwid = Math.max(1, bw - gap), y = ys(p), hh = h - m.b - y;
      if (hh < 0.5) return;
      ctx.fillStyle = accent;
      ctx.globalAlpha = this.hover === i ? 1 : 0.82;
      const rad = Math.min(4, bwid / 2, hh);
      ctx.beginPath();
      ctx.moveTo(x, h - m.b); ctx.lineTo(x, y + rad); ctx.quadraticCurveTo(x, y, x + rad, y);
      ctx.lineTo(x + bwid - rad, y); ctx.quadraticCurveTo(x + bwid, y, x + bwid, y + rad); ctx.lineTo(x + bwid, h - m.b);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
    // label the top outcomes
    const top = this.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, N > 8 ? 3 : N).filter((t) => t[0] > 0.04);
    ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillStyle = css("--text-2");
    ctx.font = `600 10.5px ${css("--mono")}`;
    for (const [p, i] of top) {
      const x = Math.min(w - 40, Math.max(m.l + 34, m.l + (i + 0.5) * bw));
      ctx.fillText(`|${i.toString(2).padStart(this.n, "0")}⟩ ${Math.round(p * 100)}%`, x, ys(p) - 4);
    }
    ctx.fillStyle = css("--muted"); ctx.font = `10.5px ${css("--mono")}`; ctx.textBaseline = "top";
    ctx.textAlign = "left"; ctx.fillText(`|${"0".repeat(this.n)}⟩`, m.l, h - m.b + 6);
    ctx.textAlign = "right"; ctx.fillText(`|${"1".repeat(this.n)}⟩`, w - m.r, h - m.b + 6);
  }
}

// ---------------------------------------------------------------- entanglement web (SVG)
export class EntanglementWeb {
  constructor(svg) { this.svg = svg; this.n = 0; }

  build(n) {
    this.n = n;
    const svg = this.svg;
    svg.innerHTML = "";
    const R = n === 1 ? 0 : n === 2 ? 80 : n > 8 ? 118 : 105, c = 150;
    const rr = n > 8 ? 19 : n > 6 ? 23 : 27, rd = rr - 7;     // node ring / disc radius: smaller for many qubits
    this.pos = [...Array(n).keys()].map((q) => {
      const a = -Math.PI / 2 + (q / n) * Math.PI * 2;
      return n === 2 ? [c + (q ? R : -R), c] : [c + R * Math.cos(a), c + R * Math.sin(a)];
    });
    this.links = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const [a, b] = [this.pos[i], this.pos[j]];
      const l = s("line", { class: "link", x1: a[0], y1: a[1], x2: b[0], y2: b[1], "stroke-width": 0, opacity: 0 });
      l.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, `<div class="tt-title">q${i} – q${j}</div><div class="tt-row"><span>mutual information</span><b>${(l._mi || 0).toFixed(2)} bit</b></div>`));
      l.addEventListener("mouseleave", hideTip);
      svg.append(l);
      this.links.push({ i, j, el: l });
    }
    this.nodes = this.pos.map(([x, y], q) => {
      const g = s("g");
      const circ = 2 * Math.PI * rr;
      g.append(s("circle", { class: "ring-bg", cx: x, cy: y, r: rr }));
      const ring = s("circle", { class: "ring", cx: x, cy: y, r: rr, "stroke-dasharray": `0 ${circ}`, transform: `rotate(-90 ${x} ${y})` });
      g.append(ring);
      g.append(s("circle", { cx: x, cy: y, r: rd, fill: qColor(q) }));
      g.append(s("text", { class: "node-label", x, y, text: `q${q}` }));
      g.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, `<div class="tt-title">q${q}</div><div class="tt-row"><span>entanglement / mixedness</span><b>${(g._s || 0).toFixed(2)} bit</b></div>`));
      g.addEventListener("mouseleave", hideTip);
      svg.append(g);
      return { g, ring, circ };
    });
  }

  set(entropy, links) {
    links.forEach(([i, j, mi]) => {
      const l = this.links.find((x) => x.i === i && x.j === j);
      if (!l) return;
      l.el._mi = mi;
      l.el.setAttribute("stroke-width", (1.5 + 4 * mi).toFixed(2));
      l.el.setAttribute("opacity", mi < 0.01 ? 0 : (0.25 + 0.75 * Math.min(1, mi)).toFixed(2));
    });
    entropy.forEach((e, q) => {
      const nd = this.nodes[q];
      nd.g._s = e;
      nd.ring.setAttribute("stroke-dasharray", `${(Math.min(1, e) * nd.circ).toFixed(1)} ${nd.circ}`);
    });
  }
}
