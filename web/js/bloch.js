// Bloch sphere drawn on a 2D canvas with a shared, draggable orthographic camera.
// Bloch coordinates: +x points out of the screen (toward the viewer), +y to the right, +z up (|0⟩).
import { css, fitCanvas, clamp } from "./util.js";

const camera = { az: -0.62, el: 0.38 };
const spheres = new Set();
export function redrawAll() { spheres.forEach((s) => s.draw()); }

function project([x, y, z]) {
  const ca = Math.cos(camera.az), sa = Math.sin(camera.az);
  const x1 = x * ca - y * sa, y1 = x * sa + y * ca;
  const ce = Math.cos(camera.el), se = Math.sin(camera.el);
  return { X: y1, Y: z * ce - x1 * se, d: x1 * ce + z * se };
}

export function rotate(v, k, th) {
  // Rodrigues' rotation of vector v about unit axis k by angle th
  const c = Math.cos(th), s = Math.sin(th);
  const dot = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  const cr = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
  return [0, 1, 2].map((i) => v[i] * c + cr[i] * s + k[i] * dot * (1 - c));
}

export class BlochSphere {
  constructor(canvas, q, color) {
    this.canvas = canvas;
    this.q = q;
    this.color = color;
    this.v = [0, 0, 1];
    this.trail = [];
    this.axis = null;          // highlighted rotation axis (unit vector) or null
    spheres.add(this);
    this._drag();
    this._ro = new ResizeObserver(() => this.draw());
    this._ro.observe(canvas);
  }

  destroy() { spheres.delete(this); this._ro.disconnect(); }

  set(v, addTrail = true) {
    this.v = v;
    if (addTrail) {
      const last = this.trail[this.trail.length - 1];
      if (!last || Math.hypot(last[0] - v[0], last[1] - v[1], last[2] - v[2]) > 0.015) {
        this.trail.push(v.slice());
        if (this.trail.length > 60) this.trail.shift();
      }
    }
  }

  clearTrail() { this.trail = []; }

  _drag() {
    let last = null;
    this.canvas.addEventListener("pointerdown", (e) => { last = [e.clientX, e.clientY]; this.canvas.setPointerCapture(e.pointerId); });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!last) return;
      camera.az += (e.clientX - last[0]) * 0.012;
      camera.el = clamp(camera.el + (e.clientY - last[1]) * 0.01, -1.3, 1.3);
      last = [e.clientX, e.clientY];
      redrawAll();
    });
    const end = () => { last = null; };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
  }

  draw() {
    const { ctx, w, h } = fitCanvas(this.canvas);
    if (w < 10) return;
    ctx.clearRect(0, 0, w, h);
    const R = Math.min(w, h) * 0.34, cx = w / 2, cy = h / 2 + 2;
    const P = (p) => { const r = project(p); return [cx + R * r.X, cy - R * r.Y, r.d]; };
    const ink = css("--text-2"), faint = css("--border-strong"), accent2 = css("--accent-2");

    // body
    const g = ctx.createRadialGradient(cx - R * 0.4, cy - R * 0.45, R * 0.1, cx, cy, R);
    g.addColorStop(0, css("--sphere-fill-1"));
    g.addColorStop(1, css("--sphere-fill-2"));
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = faint; ctx.lineWidth = 1.2; ctx.stroke();

    // great circles (back half dashed)
    const circle = (fn, alpha) => {
      const N = 96;
      for (let i = 0; i < N; i++) {
        const a = P(fn((i / N) * Math.PI * 2)), b = P(fn(((i + 1) / N) * Math.PI * 2));
        const back = a[2] + b[2] < 0;
        ctx.globalAlpha = back ? alpha * 0.45 : alpha;
        ctx.setLineDash(back ? [2, 3] : []);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.globalAlpha = 1; ctx.setLineDash([]);
    };
    ctx.strokeStyle = ink; ctx.lineWidth = 1;
    circle((t) => [Math.cos(t), Math.sin(t), 0], 0.55);
    ctx.strokeStyle = faint;
    circle((t) => [Math.cos(t), 0, Math.sin(t)], 0.8);
    circle((t) => [0, Math.cos(t), Math.sin(t)], 0.8);

    // axes
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    ctx.lineWidth = 1;
    for (const a of axes) {
      const p1 = P(a.map((v) => -v)), p2 = P(a);
      ctx.strokeStyle = faint; ctx.globalAlpha = 0.9;
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (this.axis) {
      const p1 = P(this.axis.map((v) => -1.25 * v)), p2 = P(this.axis.map((v) => 1.25 * v));
      ctx.strokeStyle = accent2; ctx.lineWidth = 2.5; ctx.shadowColor = accent2; ctx.shadowBlur = 8;
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // labels
    ctx.font = `600 ${Math.max(10, R * 0.16)}px ${css("--mono") || "monospace"}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const label = (p, t, col = ink) => { const q = P(p); ctx.fillStyle = col; ctx.globalAlpha = q[2] < -0.3 ? 0.5 : 1; ctx.fillText(t, q[0], q[1]); ctx.globalAlpha = 1; };
    label([0, 0, 1.24], "|0⟩");
    label([0, 0, -1.24], "|1⟩");
    label([1.32, 0, 0], "+x", css("--muted"));
    label([0, 1.3, 0], "+y", css("--muted"));

    // vector
    const v = this.v;
    const len = Math.hypot(v[0], v[1], v[2]);
    const tip = P(v), base = P([v[0], v[1], 0]), o = P([0, 0, 0]);
    ctx.setLineDash([3, 3]); ctx.strokeStyle = this.color; ctx.globalAlpha = 0.45; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(base[0], base[1]); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;

    // trail
    for (let i = 1; i < this.trail.length; i++) {
      const a = P(this.trail[i - 1]), b = P(this.trail[i]);
      ctx.globalAlpha = (i / this.trail.length) * 0.55;
      ctx.strokeStyle = this.color; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.globalAlpha = 1;

    if (len > 0.02) {
      ctx.strokeStyle = this.color; ctx.lineWidth = 3; ctx.lineCap = "round";
      ctx.globalAlpha = tip[2] < 0 ? 0.7 : 1;
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
      ctx.shadowColor = this.color; ctx.shadowBlur = 14;
      ctx.fillStyle = this.color;
      ctx.beginPath(); ctx.arc(tip[0], tip[1], 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0; ctx.globalAlpha = 1;
      ctx.strokeStyle = css("--surface-solid"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(tip[0], tip[1], 5.5, 0, Math.PI * 2); ctx.stroke();
    } else {
      // fully mixed: the arrow has vanished into the centre
      ctx.fillStyle = this.color; ctx.globalAlpha = 0.8;
      ctx.beginPath(); ctx.arc(o[0], o[1], 4, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
    }
  }
}
