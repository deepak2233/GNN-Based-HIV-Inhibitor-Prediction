const el = (id) => document.getElementById(id);
const palette = {
  C: ["Carbon", "#95a9bc", "#364d63"],
  N: ["Nitrogen", "#659aff", "#174bc0"],
  O: ["Oxygen", "#ff7676", "#c32837"],
  H: ["Hydrogen", "#ffffff", "#b2c8d4"],
  S: ["Sulfur", "#ffdd56", "#d89816"],
  Cl: ["Chlorine", "#96db74", "#3b9941"],
  F: ["Fluorine", "#95efbb", "#298d67"],
  P: ["Phosphorus", "#ffbc72", "#ed7334"],
  Br: ["Bromine", "#b67758", "#813b19"],
  I: ["Iodine", "#d7a4fa", "#7c43a1"],
  B: ["Boron", "#ffe2ca", "#d7ad9c"],
  Si: ["Silicon", "#ead7af", "#bcab85"],
};
const canvas = document.querySelector("canvas"),
  ctx = canvas.getContext("2d");
let geo,
  alpha = 0.18,
  beta = -0.18,
  gamma = -0.21,
  zoom = 1,
  spin = false,
  drag,
  previous = 0;
const render = () => {
  if (!geo || canvas.hidden || !canvas.clientWidth) return;
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const extent = Math.max(...geo.xyz.map((v) => Math.hypot(...v)), 2);
  const scale = Math.min((w - 60) / (2 * extent + 1), (h - 85) / (extent * 1.62 + 1)) * zoom;
  const rotate = ([a, b, c], i) => {
    const x = a * Math.cos(alpha) - c * Math.sin(alpha),
      z = a * Math.sin(alpha) + c * Math.cos(alpha);
    const y = b * Math.cos(beta) - z * Math.sin(beta),
      depth = b * Math.sin(beta) + z * Math.cos(beta);
    const dx = x * Math.cos(gamma) - y * Math.sin(gamma),
      dy = x * Math.sin(gamma) + y * Math.cos(gamma);
    const k = scale * (1 + (0.08 * depth) / extent);
    return {
      x: w / 2 + dx * k,
      y: h / 2 + dy * k,
      z: depth,
      r: k * (geo.atoms[i] === "H" ? 0.245 : 0.425),
      symbol: geo.atoms[i],
    };
  };
  const points = geo.xyz.map(rotate);
  const ball = (p) => {
    const { x, y, r, symbol } = p,
      [, top, base] = palette[symbol];
    const g = ctx.createRadialGradient(x - r * 0.34, y - r * 0.39, 0, x, y, r);
    g.addColorStop(0, "#fff");
    g.addColorStop(0.12, top);
    g.addColorStop(0.6, base);
    g.addColorStop(0.9, symbol === "H" ? "#7994a4" : "#14232bd6");
    g.addColorStop(1, base);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#b9edff36";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  };
  const bond = (p, q) => {
    const dx = q.x - p.x,
      dy = q.y - p.y,
      len = Math.hypot(dx, dy) || 1;
    const r = scale * (p.symbol === "H" || q.symbol === "H" ? 0.098 : 0.129);
    const a = (dy / len) * r,
      b = (-dx / len) * r;
    const grad = ctx.createLinearGradient(p.x - a, p.y - b, p.x + a, p.y + b);
    grad.addColorStop(0, "#445d70");
    grad.addColorStop(0.43, "#92aaba");
    grad.addColorStop(0.76, "#d1e1ea");
    grad.addColorStop(1, "#648197");
    ctx.lineWidth = r * 2;
    ctx.strokeStyle = grad;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(q.x, q.y);
    ctx.stroke();
  };
  const layers = points.map((p) => ({ z: p.z, paint: () => ball(p) }));
  for (const [i, j] of geo.bonds) {
    const p = points[i],
      q = points[j],
      m = { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2, z: (p.z + q.z) / 2 };
    // Split at the midpoint so near and far halves occlude correctly.
    for (const v of [p, q])
      layers.push({
        z: (v.z + m.z) / 2 - v.r * 0.82,
        paint: () => bond(v, { ...m, symbol: v === p ? q.symbol : p.symbol }),
      });
  }
  layers.sort((a, b) => a.z - b.z).forEach((l) => l.paint());
};
function animate(t) {
  if (!spin) return;
  alpha += Math.min(t - previous, 40) * 0.00042;
  previous = t;
  render();
  requestAnimationFrame(animate);
}
function auto(on) {
  if (on === spin) return;
  spin = on;
  el("spin").setAttribute("aria-pressed", String(spin));
  if (spin) requestAnimationFrame(animate);
}
function reset() {
  auto(false);
  alpha = 0.18;
  beta = -0.18;
  gamma = -0.21;
  zoom = 1;
  render();
}
function mode(spatial) {
  spatial = Boolean(spatial && geo);
  auto(false);
  el("viewer").classList.toggle("flat", !spatial);
  el("two").setAttribute("aria-pressed", String(!spatial));
  el("spatial").setAttribute("aria-pressed", String(spatial));
  canvas.hidden = !spatial;
  el("flat").hidden = spatial;
  render();
}
export function view(name, s) {
  geo = s.geometry;
  el("compound").textContent = name;
  el("formula").textContent = s.formula.replace(/[0-9]/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[d]);
  el("flat").src = "data:image/svg+xml;base64," + s.svg;
  el("legend").replaceChildren();
  for (const x of Object.keys(palette).filter((x) => geo?.atoms.includes(x))) {
    const span = document.createElement("span");
    span.className = "label";
    span.title = palette[x][0];
    span.dataset.symbol = x;
    span.innerHTML = '<b class="dot" style="--mark:' + palette[x][1] + '"></b>' + palette[x][0];
    el("legend").append(span);
  }
  el("spatial").disabled = !geo;
  mode(!!geo);
  reset();
}
el("two").onclick = () => mode(false);
el("spatial").onclick = () => mode(true);
el("spin").onclick = () => auto(!spin);
el("reset").onclick = reset;
el("expand").onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : el("viewer").requestFullscreen();
el("expand").hidden = !document.fullscreenEnabled;
canvas.onpointerdown = (e) => {
  auto(false);
  drag = e;
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  if (!drag) return;
  alpha += (e.clientX - drag.clientX) * 0.012;
  beta += (e.clientY - drag.clientY) * 0.012;
  drag = e;
  render();
};
canvas.onlostpointercapture = () => (drag = null);
canvas.onkeydown = (e) => {
  if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "+", "-"].includes(e.key)) return;
  auto(false);
  e.preventDefault();
  if (e.key === "+" || e.key === "-")
    zoom = Math.max(0.5, Math.min(2, zoom + (e.key === "+" ? 0.1 : -0.1)));
  else if (e.key === "ArrowLeft" || e.key === "ArrowRight")
    alpha += e.key === "ArrowLeft" ? -0.12 : 0.12;
  else beta += e.key === "ArrowUp" ? -0.12 : 0.12;
  render();
};
new ResizeObserver(render).observe(canvas);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) auto(false);
});
window.addEventListener("hashchange", () => auto(false));
