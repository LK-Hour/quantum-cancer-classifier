export const $ = (sel, el = document) => el.querySelector(sel);
export const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const SVG_NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") {
      for (const [p, val] of Object.entries(v)) {
        if (p.startsWith("--")) el.style.setProperty(p, val); else el.style[p] = val;
      }
    }
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(c));
  return el;
}

export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    if (k === "text") el.textContent = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c) el.append(c);
  return el;
}

const cssCache = new Map();
export function css(name) {
  if (!cssCache.has(name)) cssCache.set(name, getComputedStyle(document.documentElement).getPropertyValue(name).trim());
  return cssCache.get(name);
}
export function clearCssCache() { cssCache.clear(); }

export const qColor = (q) => css(`--s${(q % 6) + 1}`);
export const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
export const num = (v, d = 3) => (v >= 0 ? " " : "") + Number(v).toFixed(d);
export const deg = (r) => `${Math.round((r * 180) / Math.PI)}°`;
export const fmtInt = (v) => Number(v).toLocaleString("en-US");
export const lerp = (a, b, t) => a + (b - a) * t;
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
export const prettyClass = (c) => c.charAt(0).toUpperCase() + c.slice(1);

export function debounce(fn, ms) {
  let id;
  return (...a) => { clearTimeout(id); id = setTimeout(() => fn(...a), ms); };
}

export function setRangeFill(input) {
  const v = (input.value - input.min) / (input.max - input.min);
  input.style.setProperty("--fill", `${v * 100}%`);
}

// ---------------------------------------------------------------- tooltip
const tip = () => document.getElementById("tooltip");
export function showTip(x, y, html) {
  const t = tip();
  t.innerHTML = html;
  t.classList.add("show");
  const r = t.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
  t.style.left = `${Math.max(8, left)}px`;
  t.style.top = `${Math.max(8, top)}px`;
}
export function hideTip() { tip().classList.remove("show"); }
export function attachTip(el, html) {
  el.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, typeof html === "function" ? html() : html));
  el.addEventListener("mouseleave", hideTip);
}

let toastTimer;
export function toast(msg, error = false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.toggle("error", error);
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), error ? 5000 : 2600);
}

// canvas sized to its CSS box at device pixel ratio
export function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), hgt = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== hgt) { canvas.width = w; canvas.height = hgt; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

// ---------------------------------------------------------------- locked controls
// A control that is not available right now stays visible and explains why (hover, keyboard focus or click)
// instead of being silently disabled. lock(el, null) unlocks it.
export function lock(el, reason) {
  if (!el) return;
  el.disabled = false;
  el.classList.toggle("locked", !!reason);
  if (reason) { el.setAttribute("aria-disabled", "true"); el.dataset.lockReason = reason; }
  else { el.removeAttribute("aria-disabled"); delete el.dataset.lockReason; }
}

function lockTip(el, x, y) {
  const [title, ...rest] = el.dataset.lockReason.split("\n");
  showTip(x, y, `<div class="tt-title">${title}</div>${rest.join("<br>")}`);
}
const lockedAt = (target) => target instanceof Element ? target.closest(".locked[data-lock-reason]") : null;
document.addEventListener("click", (e) => {
  const el = lockedAt(e.target);
  if (!el) return;
  e.preventDefault(); e.stopPropagation();          // capture phase: the control's own handler never runs
  lockTip(el, e.clientX, e.clientY);
}, true);
document.addEventListener("mousemove", (e) => {
  const el = lockedAt(e.target);
  if (el) { lockTip(el, e.clientX, e.clientY); document.body.dataset.lockTip = "1"; }
  else if (document.body.dataset.lockTip) { delete document.body.dataset.lockTip; hideTip(); }
});
document.addEventListener("focusin", (e) => {
  const el = lockedAt(e.target);
  if (el) { const r = el.getBoundingClientRect(); lockTip(el, r.left, r.bottom); }
});
document.addEventListener("focusout", (e) => { if (lockedAt(e.target)) hideTip(); });
