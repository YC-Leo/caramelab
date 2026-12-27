// Runs a dessertfab page's script in Node with a minimal stand-in DOM and canvas, steps the animation clock, and prints
// what happened as JSON. Used by test_render.py; needs no browser.
import { readFileSync } from "node:fs";

const [, , file, framesArg = "600", query = ""] = process.argv;
const html = readFileSync(file, "utf8");
const dataTag = '<script id="factory-data" type="application/json">';
const d0 = html.indexOf(dataTag) + dataTag.length, d1 = html.indexOf("</script>", d0);
const s0 = html.indexOf("<script>", d1) + "<script>".length, s1 = html.lastIndexOf("</script>");
const dataText = html.slice(d0, d1), js = html.slice(s0, s1);

const stats = { fillRect: 0, strokeRect: 0, created: 0 };
class Elem {
  constructor(id) { this.id = id; this.style = { setProperty() {}, removeProperty() {} }; this.attrs = {}; this.children = [];
    this.textContent = id === "factory-data" ? dataText : ""; this.innerHTML = ""; this.value = "0"; this.className = ""; this.disabled = false; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  append(...xs) { this.children.push(...xs); }
  remove() {}
  querySelectorAll() { return []; }
  querySelector() { return new Elem("q"); }
  addEventListener() {}
  getContext() {
    return { setTransform() {}, fillRect() { stats.fillRect++; }, strokeRect() { stats.strokeRect++; },
             set fillStyle(v) {}, set strokeStyle(v) {}, set lineWidth(v) {}, set globalAlpha(v) {} };
  }
}
const els = {};
let T = 0, rafCb = null;
globalThis.document = {
  getElementById: id => (els[id] = els[id] || new Elem(id)),
  querySelector: () => new Elem("q"),
  createElement: () => { stats.created++; return new Elem("new"); },
  documentElement: { clientWidth: 1500, style: { setProperty() {}, removeProperty() {} } },
};
globalThis.matchMedia = () => ({ matches: false });
globalThis.location = { search: query };
globalThis.addEventListener = () => {};
globalThis.requestAnimationFrame = cb => { rafCb = cb; return 1; };
Object.defineProperty(globalThis, "performance", { value: { now: () => T }, configurable: true });

const out = { error: null, frames: 0 };
try {
  new Function(js)();
  const frames = +framesArg;
  for (let i = 0; i < frames && rafCb; i++) { T += 50; const cb = rafCb; rafCb = null; cb(); out.frames++; }
} catch (e) { out.error = String(e && e.stack || e); }
out.clock = (els.clock || {}).textContent;
out.shown = (els.shown || {}).textContent;
out.panel = (els.panel || {}).innerHTML;
out.sub = (els.sub || {}).innerHTML;
out.legend = (els.legend || {}).innerHTML;
out.diff = globalThis.__dessertfab && globalThis.__dessertfab.diff ? globalThis.__dessertfab.diff() : null;
out.routes = globalThis.__dessertfab ? globalThis.__dessertfab.routes() : null;
out.nodes = globalThis.__dessertfab && globalThis.__dessertfab.nodes ? globalThis.__dessertfab.nodes() : null;
out.stats = stats;
console.log(JSON.stringify(out));
