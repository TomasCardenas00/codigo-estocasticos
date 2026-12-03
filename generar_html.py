import argparse
import json
import re
from math import comb
from pathlib import Path

import algoritmo  

CARPETA = Path(__file__).resolve().parent
KATEX = CARPETA / "vendor" / "katex.min.js"
N_MAX_SIM = 40

COMPUTE = r'''
import json as _json

def compute(N):
    P = matriz_transicion(N)
    tr, ab, F, t, B = absorcion(P)
    x0 = max(1, N // 2)
    n1 = N + 1
    def dist_desde(k):
        mu0 = np.zeros(n1)
        mu0[k] = 1
        return [[n, distribucion_Xn(P, mu0, n).tolist()] for n in (1, 2, 5, 10, 50)]
    clases = clases_comunicacion(P)

    salidas = salidas_clase(P)
    bfs = []
    for c in clases:
        g, nivel, aristas = periodo_clase_detalle(P, c)
        bfs.append({"clase": c, "nivel": {str(k): v for k, v in nivel.items()}, "aristas": aristas, "d": g})

    Q, Rm = P[np.ix_(tr, tr)], P[np.ix_(tr, ab)]
    IQ = np.eye(len(tr)) - Q

    return _json.dumps({
        "binom": [[[str(comb(2 * i, j)), str(comb(2 * N - 2 * i, N - j))] for j in range(n1)] for i in range(n1)],
        "den": str(comb(2 * N, N)),
        "salidas": salidas, "bfs": bfs,
        "Q": Q.tolist(), "Rm": Rm.tolist(), "IQ": IQ.tolist(),
        "checkF": bool(np.allclose(IQ @ F, np.eye(len(tr)))),
        "N": N,
        "P": P.tolist(),
        "clases": clases,
        "tipo": {str(k): v for k, v in clasificar_estados(P).items()},
        "periodos": {str(k): int(v) for k, v in periodos(P).items()},
        "tr": tr, "ab": ab,
        "F": F.tolist(),
        "t": [float(v) for v in t],
        "B": B.tolist(),
        "checkB": bool(np.allclose(B[:, -1], np.array(tr) / N)),
        "L": matriz_limite(P).tolist(),
        "x0": x0,
        "dist": {str(k): dist_desde(k) for k in range(n1)},
    })
'''

PAGE = r'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RESULTADOS ALGORITMO</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --mute:#5b6475; --line:#dde1e8; --acc:#2f5bd3; --accbg:#e9effc; --ok:#1d7a46; --okbg:#e3f4ea; --warn:#9a5b00; --warnbg:#fdf1dc; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  main { max-width:1100px; margin:0 auto; padding:28px 20px 60px; }
  header { display:flex; flex-wrap:wrap; gap:12px 24px; align-items:flex-end; justify-content:space-between; }
  h1 { font-size:22px; margin:0; }
  .sub { margin:2px 0 0; color:var(--mute); font-size:14px; }
  .ctrl { display:flex; gap:8px; align-items:center; }
  .ctrl label { font-weight:600; }
  input[type=number] { width:72px; padding:6px 8px; font:inherit; border:1px solid var(--line); border-radius:6px; }
  button { font:inherit; cursor:pointer; }
  #run { padding:6px 14px; border:0; border-radius:6px; background:var(--acc); color:#fff; }
  #run:disabled { opacity:.5; cursor:default; }
  #status { color:var(--mute); font-size:13px; margin:6px 0 0; min-height:20px; }

  .views { display:inline-flex; gap:4px; margin-top:18px; padding:4px; background:var(--card); border:1px solid var(--line); border-radius:10px; }
  #view-sim { margin-top:14px; }
  .sim-ctrl { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; margin:0 0 16px; font-size:14px; }
  .sim-ctrl label { font-weight:600; display:flex; align-items:center; gap:6px; }
  .sim-ctrl input[type=range] { width:110px; }
  .btn { padding:6px 14px; border:1px solid var(--acc); border-radius:6px; background:var(--acc); color:#fff; font-size:14px; }
  .btn.ghost { background:var(--card); color:var(--acc); border-color:var(--line); }
  .btn:disabled { opacity:.45; cursor:default; }
  .sim-grid { display:grid; grid-template-columns:minmax(0,1.35fr) minmax(0,1fr); gap:18px; }
  @media (max-width:860px) { .sim-grid { grid-template-columns:1fr; } }
  .genbox { position:relative; height:360px; border:1px solid var(--line); border-radius:12px; overflow:hidden;
            background:radial-gradient(circle at 50% 40%, #ffffff 0%, #f3f6fb 100%); }
  .genbox canvas { display:block; width:100%; height:100%; }
  .gen-badge { position:absolute; top:10px; left:12px; background:rgba(29,35,48,.82); color:#fff; font-size:13px; font-weight:600; padding:3px 10px; border-radius:999px; }
  .gen-legend { display:flex; flex-wrap:wrap; gap:6px 18px; margin-top:10px; font-size:14px; }
  .gen-legend i { display:inline-block; width:12px; height:12px; border-radius:50%; vertical-align:-1px; margin-right:6px; }
  .sim-phase { margin:8px 0 0; font-size:14px; color:var(--mute); min-height:21px; }
  .sim-phase b.fin { color:var(--ok); }
  .probcard { border:1px solid var(--line); border-radius:12px; padding:14px 16px; background:#fafbfc; }
  .probcard h3 { margin:0 0 10px; font-size:15px; }
  .probcard .formula { font-size:1.05em; margin:4px 0 12px; overflow-x:auto; }
  .probcard .cap { font-size:13px; color:var(--mute); margin:0 0 6px; }
  .probtab { max-height:230px; overflow:auto; margin-top:10px; border:1px solid var(--line); border-radius:8px; background:#fff; }
  .probtab table { width:100%; border-collapse:collapse; font-size:13px; }
  .probtab th, .probtab td { padding:3px 10px; border-bottom:1px solid #eef0f4; text-align:right; white-space:nowrap; }
  .probtab th { position:sticky; top:0; background:#fafbfc; color:var(--mute); font-weight:600; }
  .probtab td.num { font-family:ui-monospace, Consolas, monospace; font-variant-numeric:tabular-nums; }
  .probtab tr.hit td { background:var(--accbg); color:var(--acc); font-weight:700; }
  .sim-h3 { font-size:15px; margin:20px 0 8px; }
  .sim-hist { max-height:220px; overflow:auto; border:1px solid var(--line); border-radius:8px; }
  .sim-hist table { width:100%; border-collapse:collapse; font-size:14px; }
  .sim-hist th, .sim-hist td { padding:5px 12px; border-bottom:1px solid #eef0f4; text-align:left; }
  .sim-hist th { position:sticky; top:0; background:#fafbfc; color:var(--mute); font-weight:600; }
  .sim-hist td.num { font-family:ui-monospace, Consolas, monospace; font-variant-numeric:tabular-nums; }
  .sim-hist tr[data-n] { cursor:pointer; }
  .sim-hist tr[data-n]:hover td { background:#f4f6fa; }
  .sim-hist tr.viewing td { background:var(--accbg); color:var(--acc); font-weight:600; }
  .treebox { border:1px solid var(--line); border-radius:12px; padding:12px 16px 6px; background:#fafbfc; }
  .treebox svg { display:block; max-width:760px; margin:0 auto; }
  .tree-nav { display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:center; font-size:14px; margin-bottom:6px; }
  .views button { padding:8px 22px; border:0; border-radius:7px; background:transparent; color:var(--mute); font-weight:600; font-size:15px; }
  .views button:hover { color:var(--ink); }
  .views button[aria-selected=true] { background:var(--ink); color:#fff; }
  nav { display:flex; flex-wrap:wrap; gap:6px; margin:14px 0 14px; padding-bottom:14px; border-bottom:1px solid var(--line); }
  nav button { padding:6px 12px; border:1px solid var(--line); border-radius:999px; background:var(--card); color:var(--ink); font-size:14px; }
  nav button:hover { border-color:var(--acc); }
  nav button[aria-selected=true] { background:var(--acc); border-color:var(--acc); color:#fff; }

  section.panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; }
  section.panel h2 { font-size:18px; margin:0 0 14px; }
  .desc { color:var(--mute); margin:0 0 14px; font-size:14px; }
  .desc code, .note code { background:#f0f2f5; padding:1px 5px; border-radius:4px; font-size:13px; }
  .scroll { overflow:auto; max-width:100%; }
  table.m { border-collapse:collapse; font:13px ui-monospace, Consolas, "Cascadia Mono", monospace; font-variant-numeric:tabular-nums; }
  table.m th { color:var(--mute); font-weight:600; padding:4px 8px; background:#fafbfc; position:sticky; top:0; }
  table.m th.rh { position:sticky; left:0; text-align:right; }
  table.m td { padding:4px 8px; text-align:right; border:1px solid #eef0f4; min-width:58px; }
  table.m td.z { color:#b4bac6; }
  table.t { border-collapse:collapse; font-size:14px; }
  table.t th, table.t td { padding:6px 14px; border-bottom:1px solid var(--line); text-align:left; }
  table.t th { color:var(--mute); font-weight:600; }
  table.t td.num { text-align:right; font-variant-numeric:tabular-nums; font-family:ui-monospace, Consolas, monospace; }
  .badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:13px; font-weight:600; }
  .b-rec { background:var(--okbg); color:var(--ok); }
  .b-tr { background:var(--warnbg); color:var(--warn); }
  .classes { display:flex; flex-wrap:wrap; gap:12px; }
  .cls { border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:150px; }
  .cls h3 { margin:0 0 8px; font-size:14px; color:var(--mute); font-weight:600; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }
  .chip { background:var(--accbg); color:var(--acc); border-radius:6px; padding:2px 9px; font-family:ui-monospace, Consolas, monospace; font-weight:600; }
  .note { margin:12px 0 0; font-size:14px; }
  .ok { color:var(--ok); font-weight:600; }
  .bad { color:#b3261e; font-weight:600; }
  .calc { margin-top:20px; padding:14px 16px; background:#fafbfc; border:1px solid var(--line); border-left:4px solid var(--acc); border-radius:8px; }
  .calc h3 { margin:0 0 8px; font-size:15px; }
  .calc h4 { margin:14px 0 6px; font-size:14px; font-weight:600; }
  .calc p { margin:0 0 8px; font-size:14px; }
  .calc select { font:inherit; padding:3px 6px; border:1px solid var(--line); border-radius:6px; }
  .ln { padding:4px 0; }
  .gtitle { margin:22px 0 8px; font-size:15px; }
  .gwrap { border:1px solid var(--line); border-radius:8px; background:#fcfcfd; }
  .graph { display:block; margin:0 auto; }
  .graph path:hover { opacity:1 !important; stroke:var(--acc); }
  .legend { display:flex; flex-wrap:wrap; gap:6px 18px; margin-top:10px; font-size:13px; color:var(--ink); }
  .legend i { display:inline-block; width:12px; height:12px; border-radius:50%; border:2px solid; vertical-align:-2px; margin-right:6px; }
  .lines math, .calc h4 math, .calc p math { font-size:1.12em; }
  .desc math, .sub math, h2 math { font-size:1.1em; }
  .lines { font:13px/1.7 ui-monospace, Consolas, "Cascadia Mono", monospace; font-variant-numeric:tabular-nums; max-height:420px; overflow:auto; white-space:nowrap; background:#fff; line-height:1.4; border:1px solid #eef0f4; border-radius:6px; padding:8px 12px; }
  .mute { color:var(--mute); }
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>RESULTADOS ALGORITMO</h1>
      <p class="sub" id="formula"></p>
    </div>
    <div class="ctrl" id="ctrl-alg">
      <label for="n">N =</label>
      <input id="n" type="number" min="2" max="40" value="__N__">
      <button id="run" disabled>Calcular</button>
    </div>
  </header>

  <div class="views" id="views" role="tablist"></div>

  <div id="view-alg">
    <nav id="tabs" role="tablist"></nav>
    <p id="status">Cargando Python en el navegador…</p>
    <section class="panel" id="panel" role="tabpanel"></section>
  </div>

  <div id="view-sim" hidden>
    <section class="panel">
      <h2>Simulación de generaciones</h2>
      <div class="sim-ctrl">
        <label>N = <input id="sim-n" type="number" min="2" max="__NMAX__" value="10"></label>
        <label>i inicial = <input id="sim-i" type="number" min="0" max="10" value="5"></label>
        <label class="speed">Velocidad <input id="sim-speed" type="range" min="0.25" max="4" step="0.25" value="1"> <span id="sim-speed-val">×1</span></label>
        <button id="sim-play" class="btn">Iniciar</button>
        <button id="sim-pause" class="btn ghost" disabled>Pausar</button>
        <button id="sim-step" class="btn ghost">Siguiente generación</button>
        <button id="sim-reset" class="btn ghost">Reiniciar</button>
      </div>
      <div class="sim-grid">
        <div>
          <div class="genbox">
            <canvas id="sim-canvas"></canvas>
            <div class="gen-badge" id="sim-gen">Generación 0</div>
          </div>
          <div class="gen-legend" id="sim-legend"></div>
          <p class="sim-phase" id="sim-phase"></p>
        </div>
        <div class="probcard">
          <h3>Probabilidad de transición</h3>
          <div id="sim-prob"></div>
        </div>
      </div>
      <h3 class="sim-h3">Historial</h3>
      <div class="sim-hist" id="sim-hist"></div>
      <h3 class="sim-h3">Cómo se formó la generación</h3>
      <div class="treebox" id="sim-tree"></div>
    </section>
  </div>
</main>

<script type="application/json" id="data-inicial">__DATA__</script>
<script type="application/json" id="data-sim">__SIM__</script>
<script type="text/plain" id="py-src">__PYSRC__</script>
<script type="text/plain" id="py-compute">__COMPUTE__</script>
<script>__KATEX__</script>
<script src="https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js"></script>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f4 = v => Math.abs(v) < 5e-5 ? "0" : (+v.toFixed(4)).toString();
let D = JSON.parse($("data-inicial").textContent);
let current = "P";

function matrix(M, rows, cols, max) {
  max = max || Math.max(1e-12, ...M.flat());
  let h = '<div class="scroll"><table class="m"><thead><tr><th></th>' +
          cols.map(c => `<th>${esc(c)}</th>`).join("") + "</tr></thead><tbody>";
  M.forEach((r, i) => {
    h += `<tr><th class="rh">${esc(rows[i])}</th>`;
    r.forEach(v => {
      const zero = Math.abs(v) < 5e-5;
      const a = Math.min(1, Math.max(0, v) / max) * 0.75;
      const style = v > 5e-5 ? `background:rgba(47,91,211,${a.toFixed(3)});${a > 0.4 ? "color:#fff;" : ""}` : "";
      h += `<td class="${zero ? "z" : ""}" style="${style}">${f4(v)}</td>`;
    });
    h += "</tr>";
  });
  return h + "</tbody></table></div>";
}

const tex = (s, display) => katex.renderToString(s, {output: "mathml", throwOnError: false, displayMode: !!display});
const T = (s, ...v) => tex(String.raw(s, ...v));                                      // solo formula
const M = (s, ...v) => String.raw(s, ...v).replace(/\$([^$]+)\$/g, (_, x) => tex(x));  // texto con $...$

const states = n => Array.from({length: n + 1}, (_, i) => i);
const badge = t => `<span class="badge ${t.startsWith("rec") || t === "cerrada" ? "b-rec" : "b-tr"}">${esc(t)}</span>`;
const head = title => `<h2>${title}</h2>`;
const sum = a => a.reduce((x, y) => x + y, 0);
const tvec = v => String.raw`\left(` + v.map(f4).join(",\\ ") + String.raw`\right)`;
const set = a => String.raw`\{` + a.join(",\\ ") + String.raw`\}`;
const NZ = 1e-15;

const calc = body => `<div class="calc"><h3>Cálculo</h3>${body}</div>`;
const sub = (t, body) => `<h4>${t}</h4>${body}`;
function lines(arr, cap = 300) {
  const extra = arr.length > cap ? `<div class="ln mute">… y ${arr.length - cap} líneas más</div>` : "";
  return `<div class="lines">${arr.slice(0, cap).map(l => `<div class="ln">${l}</div>`).join("")}${extra}</div>`;
}
const check = (ok, label) => `<p class="note">${label}: <span class="${ok ? "ok" : "bad"}">${ok ? "✓ se cumple" : "✗ no se cumple"}</span></p>`;

function graph(d) {
  const N = d.N, S = states(N), r = 22;
  const gap = N <= 6 ? 175 : N <= 10 ? 120 : N <= 16 ? 84 : 60;
  const showLbl = N <= 6;
  const a = 40 * Math.PI / 180, sx = r * Math.sin(a), sy = r * Math.cos(a);
  const H = span => 30 + 44 * Math.sqrt(span);
  const edges = [];
  S.forEach(i => S.forEach(j => { if (d.P[i][j] > NZ) edges.push([i, j, d.P[i][j]]); }));
  const up = Math.max(70, ...edges.filter(e => e[1] > e[0]).map(e => H(e[1] - e[0])));
  const dn = Math.max(20, ...edges.filter(e => e[1] < e[0]).map(e => H(e[0] - e[1])));
  const padX = 50, y = up + r + 24, W = padX * 2 + gap * N, Hh = y + r + dn + 58;
  const X = i => padX + gap * i;
  const cls = {};
  d.clases.forEach((c, k) => c.forEach(s => cls[s] = k));
  const rec = i => d.tipo[i].startsWith("rec");
  const col = i => rec(i) ? ["#e3f4ea", "#1d7a46"] : ["#fdf1dc", "#9a5b00"];
  const ec = "#5b6b8c";
  const halo = 'paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round"';

  let boxes = "", paths = "", labels = "", nodes = "";
  d.clases.forEach((c, k) => {
    const x0 = X(Math.min(...c)) - r - 12, x1 = X(Math.max(...c)) + r + 12;
    const [, stroke] = col(c[0]);
    boxes += `<rect x="${x0}" y="${y - r - 12}" width="${x1 - x0}" height="${2 * r + 24}" rx="14" fill="none" stroke="${stroke}" stroke-dasharray="5 4" opacity=".7"/>`
           + `<text x="${(x0 + x1) / 2}" y="${Hh - 12}" text-anchor="middle" font-size="12" fill="${stroke}" font-weight="600">Clase ${k + 1} · ${rec(c[0]) ? "cerrada" : "abierta"}</text>`
           + `<line x1="${(x0 + x1) / 2}" y1="${Hh - 26}" x2="${(x0 + x1) / 2}" y2="${y + r + 12}" stroke="${stroke}" stroke-dasharray="2 3" opacity=".35"/>`;
  });
  edges.forEach(([i, j, p]) => {
    const w = (1 + 3 * p).toFixed(2), op = (0.35 + 0.65 * p).toFixed(2);
    const tip = `<title>P(${i}→${j}) = ${f4(p)}</title>`;
    let dpath, lx, ly;
    if (i === j) {
      const x = X(i), s1 = r * Math.sin(0.35), c1 = r * Math.cos(0.35);
      dpath = `M${x - s1},${y - c1} C${x - 36},${y - r - 64} ${x + 36},${y - r - 64} ${x + s1},${y - c1}`;
      lx = x; ly = y - r - 54;
    } else if (j > i) {
      const h = H(j - i), x0 = X(i) + sx, x2 = X(j) - sx, yy = y - sy;
      dpath = `M${x0},${yy} Q${(x0 + x2) / 2},${yy - 2 * h} ${x2},${yy}`;
      lx = (x0 + x2) / 2; ly = yy - h + 4;
    } else {
      const h = H(i - j), x0 = X(i) - sx, x2 = X(j) + sx, yy = y + sy;
      dpath = `M${x0},${yy} Q${(x0 + x2) / 2},${yy + 2 * h} ${x2},${yy}`;
      lx = (x0 + x2) / 2; ly = yy + h + 4;
    }
    paths += `<path d="${dpath}" fill="none" stroke="${ec}" stroke-width="${w}" opacity="${op}" marker-end="url(#ah)">${tip}</path>`;
    if (showLbl) labels += `<text x="${lx}" y="${ly}" text-anchor="middle" font-size="12" fill="#1d2330" ${halo}>${f4(p)}</text>`;
  });
  S.forEach(i => {
    const [fill, stroke] = col(i);
    nodes += `<g><title>Estado ${i}: ${d.tipo[i]}</title><circle cx="${X(i)}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`
           + `<text x="${X(i)}" y="${y + 5}" text-anchor="middle" font-size="15" font-weight="700" fill="${stroke}">${i}</text></g>`;
  });
  const svg = `<svg class="graph" width="${W}" height="${Hh}" viewBox="0 0 ${W} ${Hh}" font-family="system-ui, sans-serif" role="img" aria-label="Grafo de transición de estados">`
    + `<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="${ec}"/></marker></defs>`
    + boxes + paths + labels + nodes + "</svg>";
  const legend = `<div class="legend">
      <span><i style="background:#e3f4ea;border-color:#1d7a46"></i>recurrente positivo (clase cerrada)</span>
      <span><i style="background:#fdf1dc;border-color:#9a5b00"></i>transitorio (clase abierta)</span>
      <span>Arcos de arriba: hacia estados mayores · de abajo: hacia menores · grosor ∝ ${T`P_{ij}`}</span>
      <span class="mute">${showLbl ? "" : "Etiquetas ocultas para N > 6: "}pasa el cursor por una flecha para ver su probabilidad</span>
    </div>`;
  return `<div class="scroll gwrap">${svg}</div>` + legend;
}

let rowSel = 1;
function setRow(v) { rowSel = +v; show(current); }
let x0Sel = null;
function setX0(v) { x0Sel = +v; show(current); }

const TABS = [
  ["P", "Matriz P", d => {
      const N = d.N, i = Math.min(rowSel, N), den = BigInt(d.den);
      const ls = states(N).map(j => {
        const [a, b] = d.binom[i][j];
        const prod = BigInt(a) * BigInt(b);
        return T`P_{${i},${j}} = \dfrac{\binom{${2 * i}}{${j}}\binom{${2 * N - 2 * i}}{${N - j}}}{\binom{${2 * N}}{${N}}} = \dfrac{${a}\cdot ${b}}{${den}} = \dfrac{${prod}}{${den}} = \mathbf{${f4(d.P[i][j])}}`;
      });
      ls.push(T`\sum_{j} P_{${i},j} = ${d.P[i].map(f4).join(" + ")} = ${f4(sum(d.P[i]))}`);
      const opts = states(N).map(k => `<option value="${k}"${k === i ? " selected" : ""}>fila i = ${k}</option>`).join("");
      return head("Matriz de transición P")
        + matrix(d.P, states(N), states(N), 1)
        + calc(`<p>${M`Denominador común: $\binom{${2 * N}}{${N}} = ${d.den}$.`} Fila a desarrollar: <select onchange="setRow(this.value)">${opts}</select></p>` + lines(ls));
    }],

  ["clases", "Clases", d => head("Clases de comunicación")
        + '<div class="classes">' + d.clases.map((c, k) => {
            const tipo = d.tipo[c[0]];
            return `<div class="cls"><h3>Clase ${k + 1}</h3><div class="chips">${c.map(s => `<span class="chip">${s}</span>`).join("")}</div>${badge(tipo.startsWith("rec") ? "cerrada" : "abierta")}</div>`;
          }).join("") + "</div>"
        + `<h4 class="gtitle">Grafo de transición de estados</h4>` + graph(d)],

  ["tipo", "Clasificación", d => head("Clasificación de estados")
      + '<table class="t"><thead><tr><th>Estado</th><th>Tipo</th><th>Tiempo medio de recurrencia</th></tr></thead><tbody>'
      + states(d.N).map(i => `<tr><td class="num">${i}</td><td>${badge(d.tipo[i])}</td><td class="num">${d.ab.includes(i) ? "1" : "∞"}</td></tr>`).join("")
      + "</tbody></table>"
      + calc(`<p>${M`Para cada clase $C$ se suma la probabilidad de salir de ella: $\displaystyle\sum_{i \in C,\; j \notin C} P_{ij}$.`}</p>` + lines(d.salidas.flatMap(s => {
          const C = T`C = ${set(s.clase)}`;
          if (s.suma < NZ) {
            return [`${C}: ${T`\sum = 0`} → cerrada → <b>recurrente positivo</b>`]
              .concat(s.clase.map(i => T`\quad P_{${i},${i}} = ${f4(d.P[i][i])} \;\Rightarrow\; m_{${i}} = \dfrac{1}{\pi_{${i}}} = \mathbf{1}`));
          }
          return [`${C}: ${T`\sum = ${s.det.map(([i, j]) => `P_{${i},${j}}`).join(" + ")}`}`,
                  `${T`\quad = ${s.det.map(x => f4(x[2])).join(" + ")} = ${f4(s.suma)} > 0`} → abierta → <b>transitorio</b> (${T`m = \infty`})`];
        })))],

  ["per", "Periodos", d => head("Periodo de cada estado")
      + '<table class="t"><thead><tr><th>Estado</th><th>Periodo d</th><th></th></tr></thead><tbody>'
      + states(d.N).map(i => `<tr><td class="num">${i}</td><td class="num">${d.periodos[i]}</td><td>${d.periodos[i] === 1 ? "aperiódico" : "periódico"}</td></tr>`).join("")
      + "</tbody></table>"
      + calc(`<p>${M`Recorrido en anchura (BFS) desde el primer estado de cada clase, con niveles $\ell(\cdot)$. Por cada arista $u \to v$ dentro de la clase cuyo destino ya tiene nivel: $g \leftarrow \gcd\big(g,\ \ell(u) + 1 - \ell(v)\big)$.`}</p>`
          + d.bfs.map(b => sub(M`Clase $${set(b.clase)}$`, lines(
              [T`${Object.entries(b.nivel).map(([k, v]) => `\\ell(${k}) = ${v}`).join(",\\quad ")}`]
              .concat(b.aristas.map(([u, v, dif, g]) =>
                T`${u} \to ${v}:\quad ${b.nivel[u]} + 1 - ${b.nivel[v]} = ${dif}, \qquad g = ${g}`))
              .concat([T`d = \mathbf{${b.d}}`]), 200))).join(""))],

  ["F", "Matriz F", d => head("Matriz fundamental F")
      + matrix(d.F, d.tr, d.tr)
      + calc(
          sub(M`1. $Q = P_{T,T}$ (transitorios × transitorios)`, matrix(d.Q, d.tr, d.tr, 1))
        + sub(M`2. $I - Q$`, matrix(d.IQ, d.tr, d.tr, 1))
        + sub(M`3. $F = (I - Q)^{-1}$`, check(d.checkF, M`Comprobación $(I - Q)\,F = I$`)))],

  ["t", "Tiempos de absorción", d => {
      const mx = Math.max(...d.t);
      return head("Tiempo medio de absorción")
        + '<table class="t"><thead><tr><th>Estado inicial</th><th>t</th><th style="width:320px"></th></tr></thead><tbody>'
        + d.tr.map((i, k) => `<tr><td class="num">${i}</td><td class="num">${f4(d.t[k])}</td><td><div style="height:12px;border-radius:3px;background:var(--acc);width:${(100 * d.t[k] / mx).toFixed(1)}%"></div></td></tr>`).join("")
        + "</tbody></table>"
        + calc(`<p>${M`Cada $t_i$ es la suma de la fila $i$ de $F$: $\displaystyle t_i = \sum_{j \in T} F_{ij}$.`}</p>`
          + lines(d.tr.map((i, k) => T`t_{${i}} = ${d.F[k].map(f4).join(" + ")} = \mathbf{${f4(d.t[k])}}`)));
    }],

  ["B", "Prob. de absorción", d => head("Probabilidades de absorción")
      + matrix(d.B, d.tr, d.ab.map(a => "→ " + a), 1)
      + check(d.checkB, M`Comprobación $B_{i,N} = i/N$`)
      + calc(
          sub(M`1. $R = P_{T,A}$ (transitorios × absorbentes)`, matrix(d.Rm, d.tr, d.ab.map(a => "→ " + a), 1))
        + sub(M`2. $\displaystyle B_{ia} = \sum_{j \in T} F_{ij}\,R_{ja}$ (solo términos con $R_{ja} \neq 0$)`, lines(d.tr.flatMap((i, k) => d.ab.map((a, m) => {
            const terms = d.tr.map((j, l) => [d.F[k][l], d.Rm[l][m]]).filter(x => x[1] > NZ);
            return T`B_{${i} \to ${a}} = ${terms.map(([f, r]) => `${f4(f)} \\cdot ${f4(r)}`).join(" + ") || "0"} = \mathbf{${f4(d.B[k][m])}}`;
          }))))
        + sub(M`3. Comparación con $i/N$`, lines(d.tr.map((i, k) =>
            T`B_{${i} \to ${d.N}} = ${f4(d.B[k][d.B[k].length - 1])} \qquad \tfrac{${i}}{${d.N}} = ${f4(i / d.N)}`))))],

  ["L", "Límite Pⁿ", d => head(M`Matriz límite $\lim_{n\to\infty} P^{n}$`)
      + matrix(d.L, states(d.N), states(d.N), 1)
      + calc("<p>Los estados transitorios se abandonan con probabilidad 1, así que sus columnas valen 0 en el límite.</p>" + lines(states(d.N).map(i => {
          if (d.ab.includes(i)) return T`\text{fila } ${i}:\quad P_{${i},${i}} = 1 \;\Rightarrow\; L_{${i},${i}} = \mathbf{1}` + ", resto 0";
          const k = d.tr.indexOf(i);
          return T`\text{fila } ${i}:\quad ${d.ab.map((s, m) => `L_{${i},${s}} = B_{${i} \\to ${s}} = \\mathbf{${f4(d.B[k][m])}}`).join(",\\qquad ")}` + ", resto 0";
        })))],

  ["dist", "Distribución Xₙ", d => {
      const x0 = x0Sel !== null && x0Sel <= d.N ? x0Sel : d.x0, dist = d.dist[x0];
      const mu0 = states(d.N).map(i => i === x0 ? 1 : 0);
      const mu1 = dist[0][1], mu2 = dist[1][1];
      const opts = states(d.N).map(k => `<option value="${k}"${k === x0 ? " selected" : ""}>${k}</option>`).join("");
      return head(M`Distribución de $X_n$ con $X_0 = ${x0}$`)
        + `<p class="x0-sel">${M`Estado inicial $X_0$:`} <select onchange="setX0(this.value)">${opts}</select>`
        + (d.ab.includes(x0) ? ` <span class="mute">(estado absorbente: la cadena se queda en ${x0})</span>` : "") + "</p>"
        + matrix(dist.map(r => r[1]), dist.map(r => "n = " + r[0]), states(d.N), 1)
        + calc(
            sub("1. Distribución inicial", lines([T`\mu_0 = e_{${x0}} = ${tvec(mu0)}`]))
          + sub(M`2. $n = 1$: $\mu_1 = \mu_0\,P$ = fila ${x0} de $P$`, lines([T`\mu_1 = ${tvec(mu1)}`]))
          + sub(M`3. $n = 2$: $\displaystyle \mu_2(j) = \sum_k \mu_1(k)\,P_{kj}$`, lines(states(d.N).map(j => {
              const terms = states(d.N).filter(k => mu1[k] > NZ && d.P[k][j] > NZ);
              return T`\mu_2(${j}) = ${terms.map(k => `${f4(mu1[k])} \\cdot ${f4(d.P[k][j])}`).join(" + ") || "0"} = \mathbf{${f4(mu2[j])}}`;
            })))
          + sub(M`4. $n = 5, 10, 50$: fila ${x0} de $P^{n}$. Comprobación: $\sum_j \mu_n(j) = 1$`,
              lines(dist.map(([n, v]) => T`n = ${n}:\quad \sum_j \mu_{${n}}(j) = ${v.map(f4).join(" + ")} = ${f4(sum(v))}`))));
    }],

];

function renderTabs() {
  $("tabs").innerHTML = TABS.map(([id, label]) =>
    `<button role="tab" data-id="${id}" aria-selected="${id === current}">${label}</button>`).join("");
}
function show(id) {
  current = id;
  renderTabs();
  $("panel").innerHTML = TABS.find(t => t[0] === id)[2](D);
  if (view === "alg") history.replaceState(null, "", "#" + id);
}

const COL = {A: "#e4572e", a: "#17a398"};
const SIM = {N: 10, i0: 5, i: 5, gen: 0, playing: false, paused: false, working: false, pending: 0,
             speed: 1, parts: [], hist: [], last: null, epoch: 0, ready: false};
let cv, ctx, W = 0, H = 0;

const SD = JSON.parse($("data-sim").textContent);
const binom = (n, k) => k < 0 || k > n ? 0n : BigInt(SD.C[n][k]);
const pij = (N, i, j) => SD.P[N][i][j];
const absorbed = () => SIM.i === 0 || SIM.i === SIM.N;
const dur = ms => SIM.pending > 1 ? 0 : ms / SIM.speed;

let simT = 0, lastTick = 0;
const tweens = new Set();
function anim(ms, fn) {
  if (ms <= 0) { fn(1); return Promise.resolve(); }
  return new Promise(res => tweens.add({t0: simT, ms, fn, res}));
}

function radius() { return Math.max(3, Math.min(15, Math.sqrt(W * H / (2 * SIM.N)) * 0.2)); }
function particle(type, x, y) {
  const R = radius(), a = Math.random() * 2 * Math.PI, v = 0.8 + Math.random() * 0.8;
  return {type, x: x ?? R + Math.random() * (W - 2 * R), y: y ?? R + 30 + Math.random() * (H - 2 * R - 30),
          vx: Math.cos(a) * v, vy: Math.sin(a) * v, s: 1, alpha: 1, sel: false};
}
function simSize() {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (!r.width) return;
  W = r.width; H = r.height;
  cv.width = W * dpr; cv.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function tick() {
  const now = performance.now(), dt = Math.min(100, now - (lastTick || now));
  lastTick = now;
  if (!W) simSize();
  const R = radius();
  if (!SIM.paused) {
    simT += dt;
    for (const p of SIM.parts) {
      p.x += p.vx * dt * 0.06; p.y += p.vy * dt * 0.06;
      if (p.x < R) { p.x = R; p.vx = Math.abs(p.vx); }
      if (p.x > W - R) { p.x = W - R; p.vx = -Math.abs(p.vx); }
      if (p.y < R) { p.y = R; p.vy = Math.abs(p.vy); }
      if (p.y > H - R) { p.y = H - R; p.vy = -Math.abs(p.vy); }
    }
    for (const tw of [...tweens]) {
      const k = Math.min(1, (simT - tw.t0) / tw.ms);
      tw.fn(k);
      if (k >= 1) { tweens.delete(tw); tw.res(); }
    }
  }
  ctx.clearRect(0, 0, W, H);
  for (const p of SIM.parts) {
    ctx.globalAlpha = p.alpha;
    ctx.beginPath(); ctx.arc(p.x, p.y, R * p.s, 0, 2 * Math.PI);
    ctx.fillStyle = COL[p.type]; ctx.fill();
    if (p.sel) { ctx.lineWidth = 2.5; ctx.strokeStyle = "#1d2330"; ctx.stroke(); }
    if (R >= 9 && p.s > 0.6) {
      ctx.fillStyle = "#fff"; ctx.font = `600 ${Math.round(R * 0.95)}px system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(p.type, p.x, p.y + 0.5);
    }
  }
  ctx.globalAlpha = 1;
}
function loop() { tick(); requestAnimationFrame(loop); }

function rowChart(N, i, j) {
  const row = Array.from({length: N + 1}, (_, k) => pij(N, i, k));
  const mx = Math.max(...row), w = 340, h = 170, pb = 22, pt = 30, bw = w / (N + 1);
  const vals = N <= 8;
  let bars = "";
  row.forEach((p, k) => {
    const bh = (h - pb - pt) * p / mx, x = k * bw, y = h - pb - bh, hit = k === j, cx = (x + bw / 2).toFixed(1);
    bars += `<rect x="${(x + bw * 0.12).toFixed(1)}" y="${y.toFixed(1)}" width="${(bw * 0.76).toFixed(1)}" height="${Math.max(0, bh).toFixed(1)}" rx="2" fill="${hit ? "var(--acc)" : "#c9d1e0"}"><title>P(${i}→${k}) = ${f4(p)}</title></rect>`;
    if (N <= 20 || k % 5 === 0) bars += `<text x="${cx}" y="${h - 6}" text-anchor="middle" font-size="10" fill="#5b6475">${k}</text>`;
    if (vals || hit) bars += `<text x="${cx}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="${hit ? 10.5 : 9}" font-weight="${hit ? 700 : 400}" fill="${hit ? "var(--acc)" : "#5b6475"}">${f4(p)}</text>`;
  });
  const table = '<div class="probtab"><table><thead><tr><th>j</th><th>P<sub>' + i + ',j</sub></th><th>fórmula</th></tr></thead><tbody>'
    + row.map((p, k) => `<tr class="${k === j ? "hit" : ""}"><td class="num">${k}</td><td class="num">${p > 0 && p < 5e-5 ? p.toExponential(2) : f4(p)}</td><td class="num">${binom(2 * i, k) * binom(2 * N - 2 * i, N - k)} / ${binom(2 * N, N)}</td></tr>`).join("")
    + "</tbody></table></div>";
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="Fila ${i} de la matriz P">${bars}</svg>` + table;
}

function sampleA(N, i) {
  const pool = Array.from({length: 2 * N}, (_, k) => k < 2 * i);
  for (let k = pool.length - 1; k > 0; k--) { const r = Math.floor(Math.random() * (k + 1)); [pool[k], pool[r]] = [pool[r], pool[k]]; }
  return pool.slice(0, N).filter(Boolean).length;
}
function otraSeleccion(N, i, j) {
  let k = j;
  for (let t = 0; t < 40 && k === j; t++) k = sampleA(N, i);
  return k;
}

function pill(cx, y, maxW, nA, na, r, opt = {}) {
  const gap = Math.max(4, r * 0.55), step = 2 * r + gap, pad = Math.max(10, r + 4), n = nA + na;
  const perRow = Math.max(1, Math.min(n, Math.floor((maxW - 2 * pad + gap) / step)));
  const rows = Math.ceil(n / perRow);
  const w = perRow * step - gap + 2 * pad, h = rows * step - gap + 2 * pad, x0 = cx - w / 2;
  let c = "";
  for (let k = 0; k < n; k++) {
    const row = Math.floor(k / perRow), col = k % perRow;
    c += `<circle cx="${(x0 + pad + r + col * step).toFixed(1)}" cy="${(y + pad + r + row * step).toFixed(1)}" r="${r}" fill="${k < nA ? COL.A : COL.a}"/>`;
  }
  const stroke = opt.hit ? `stroke="var(--acc)" stroke-width="3"` : `stroke="#9aa5b8" stroke-width="1.5"`;
  const svg = `<g opacity="${opt.dim ? 0.6 : 1}"><rect x="${x0.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="${Math.min(h / 2, 30).toFixed(1)}" fill="#fff" ${stroke}/>${c}</g>`;
  return {svg, w, h};
}

function simTree() {
  const el = $("sim-tree");
  if (!SIM.hist.length) {
    el.innerHTML = '<p class="mute" style="margin:8px 0">Pulsa Siguiente generación para ver cómo se forma cada generación.</p>';
    return;
  }
  const ult = SIM.hist[0].n, n = SIM.view ?? ult, h = SIM.hist.find(r => r.n === n), N = SIM.N;
  const W = 760, r = N <= 8 ? 13 : N <= 14 ? 10 : N <= 24 ? 7 : 5, mid = W / 2;
  const txt = (x, y, t, extra = "") => `<text x="${x}" y="${y}" text-anchor="middle" ${extra}>${t}</text>`;
  let y = 26, g = txt(mid, y, `Generación ${n - 1} — gen padre (estado ${h.i})`, 'font-size="18" font-weight="700" fill="#1d2330"');
  y += 14;
  const padre = pill(mid, y, W - 120, h.i, N - h.i, r);
  g += padre.svg; y += padre.h;
  g += `<line x1="${mid}" y1="${y + 6}" x2="${mid}" y2="${y + 44}" stroke="#5b6475" stroke-width="1.5" marker-end="url(#tf)"/>`
     + `<text x="${mid + 16}" y="${y + 30}" font-size="14" fill="#1d2330">Duplicación: ${2 * h.i} genes A y ${2 * N - 2 * h.i} genes a</text>`;
  y += 52;
  const pool = pill(mid, y, W - 20, 2 * h.i, 2 * N - 2 * h.i, r);
  g += pool.svg; y += pool.h;
  const c1 = W / 4, c2 = 3 * W / 4, yb = y + 58;
  g += `<path d="M${mid},${y + 6} V${yb - 18} M${c1},${yb + 6} V${yb - 18} H${c2} V${yb + 6}" fill="none" stroke="#5b6475" stroke-width="1.5"/>`
     + `<text x="${mid + 14}" y="${y + 24}" font-size="14" fill="#1d2330">Selección aleatoria de N = ${N}</text>`;
  y = yb + 14;
  const h1 = pill(c1, y, W / 2 - 24, h.j, N - h.j, r, {hit: true});
  const h2 = pill(c2, y, W / 2 - 24, h.alt, N - h.alt, r, {dim: true});
  g += h1.svg + h2.svg;
  y += Math.max(h1.h, h2.h) + 26;
  g += txt(c1, y, `Hijo 1: Estado ${h.j}`, 'font-size="17" font-weight="700" fill="var(--acc)"')
     + txt(c2, y, `Hijo 2: Estado ${h.alt}`, 'font-size="17" fill="#5b6475"');
  y += 20;
  g += txt(c1, y, `obtenido · P(${h.i}→${h.j}) = ${f4(h.p)}`, 'font-size="13" fill="#5b6475"')
     + txt(c2, y, `otra selección posible · P(${h.i}→${h.alt}) = ${f4(h.pAlt)}`, 'font-size="13" fill="#5b6475"');
  y += 14;
  const svg = `<svg viewBox="0 0 ${W} ${y}" width="100%" role="img" aria-label="Árbol de la generación ${n}">`
    + `<defs><marker id="tf" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M1,1 L9,5 L1,9" fill="none" stroke="#5b6475" stroke-width="1.6"/></marker></defs>`
    + g + "</svg>";
  el.innerHTML = `<div class="tree-nav">`
    + `<button class="btn ghost" data-nav="prev" ${n <= 1 ? "disabled" : ""}>◀ Anterior</button>`
    + `<span>Generación <b>${n}</b> de ${ult}</span>`
    + `<button class="btn ghost" data-nav="next" ${n >= ult ? "disabled" : ""}>Siguiente ▶</button>`
    + `<button class="btn ghost" data-nav="last" ${n >= ult ? "disabled" : ""}>Última</button></div>`
    + svg;
}
function treeNav(e) {
  const b = e.target.closest("[data-nav]");
  if (!b) return;
  const ult = SIM.hist.length ? SIM.hist[0].n : 0, n = SIM.view ?? ult;
  const m = b.dataset.nav === "prev" ? n - 1 : b.dataset.nav === "next" ? n + 1 : ult;
  SIM.view = m >= ult ? null : Math.max(1, m);
  simRender();
}
function histClick(e) {
  const tr = e.target.closest("tr[data-n]");
  if (!tr) return;
  const ult = SIM.hist[0].n, n = +tr.dataset.n;
  SIM.view = n >= ult ? null : n;
  simRender();
}

function simRender() {
  const {N, i, gen} = SIM;
  $("sim-gen").textContent = `Generación ${gen}` + (SIM.paused ? " · en pausa" : "");
  simLegend();
  const L = SIM.last;
  if (L) {
    const a = binom(2 * L.i, L.j), b = binom(2 * N - 2 * L.i, N - L.j), den = binom(2 * N, N);
    $("sim-prob").innerHTML =
      `<div class="formula">${T`P_{${L.i},${L.j}} = \dfrac{\binom{${2 * L.i}}{${L.j}}\binom{${2 * N - 2 * L.i}}{${N - L.j}}}{\binom{${2 * N}}{${N}}} = \dfrac{${a}\cdot ${b}}{${den}} = \mathbf{${f4(L.p)}}`}</div>`
      + `<p class="cap">${M`Fila $i = ${L.i}$ de $P$: probabilidad de pasar a cada estado $j$. En azul, el estado obtenido $j = ${L.j}$.`}</p>`
      + rowChart(N, L.i, L.j);
  } else {
    $("sim-prob").innerHTML =
      `<div class="formula">${T`P_{${i},j} = \dfrac{\binom{${2 * i}}{j}\binom{${2 * N - 2 * i}}{${N} - j}}{\binom{${2 * N}}{${N}}}`}</div>`
      + `<p class="cap">${M`Probabilidades para la próxima generación desde $i = ${i}$, para cada estado $j$.`}</p>`
      + rowChart(N, i, -1);
  }
  $("sim-hist").innerHTML = SIM.hist.length
    ? '<table><thead><tr><th>Generación</th><th>Transición</th><th>P<sub>ij</sub></th></tr></thead><tbody>'
      + SIM.hist.map(r => `<tr data-n="${r.n}" class="${r.n === (SIM.view ?? SIM.hist[0].n) ? "viewing" : ""}"><td class="num">${r.n}</td><td class="num">${r.i} → ${r.j}</td><td class="num">${f4(r.p)}</td></tr>`).join("")
      + "</tbody></table>"
    : '<p class="mute" style="margin:8px 12px">Todavía no hay generaciones. Pulsa Iniciar o Siguiente generación.</p>';
  simTree();
  if (absorbed()) {
    $("sim-phase").innerHTML = SIM.i === N
      ? `<b class="fin">El gen A se fijó</b> en la generación ${gen}: estado absorbente ${T`i = N = ${N}`}.`
      : `<b class="fin">El gen A se extinguió</b> en la generación ${gen}: estado absorbente ${T`i = 0`}.`;
  }
  simButtons();
}
function simButtons() {
  const fin = absorbed();
  $("sim-play").textContent = SIM.paused ? "Continuar" : "Iniciar";
  $("sim-play").disabled = fin || (SIM.playing && !SIM.paused);
  $("sim-pause").disabled = fin || SIM.paused || !SIM.working;
  $("sim-step").disabled = fin;
  $("sim-gen").textContent = `Generación ${SIM.gen}` + (SIM.paused ? " · en pausa" : "");
}
const phase = html => { $("sim-phase").innerHTML = html; };
function simLegend() {
  const {N, i} = SIM;
  $("sim-legend").innerHTML =
      `<span><i style="background:${COL.A}"></i>Gen A: ${T`i = ${i}`}</span>`
    + `<span><i style="background:${COL.a}"></i>Gen a: ${T`N - i = ${N - i}`}</span>`;
}

function simReset() {
  SIM.epoch++;
  Object.assign(SIM, {playing: false, paused: false, working: false, pending: 0});
  tweens.clear();
  const N = Math.max(2, Math.min(SD.nmax, parseInt($("sim-n").value, 10) || 10));
  $("sim-n").value = N; $("sim-i").max = N;
  let i0 = parseInt($("sim-i").value, 10);
  i0 = Number.isNaN(i0) ? Math.floor(N / 2) : Math.max(0, Math.min(N, i0));
  $("sim-i").value = i0;
  Object.assign(SIM, {N, i0, i: i0, gen: 0, hist: [], last: null, view: null});
  SIM.parts = Array.from({length: N}, (_, k) => particle(k < i0 ? "A" : "a"));
  phase("Ajusta N y el número inicial de genes A, y pulsa Iniciar o Siguiente generación.");
  simRender();
}

async function generation(ep) {
  const {N, i} = SIM;
  phase(`1. Replicación: cada gen se copia → ${T`2i = ${2 * i}`} genes A y ${T`2N - 2i = ${2 * N - 2 * i}`} genes a.`);
  const clones = SIM.parts.map(p => { const c = particle(p.type, p.x, p.y); c.s = 0; return c; });
  SIM.parts.push(...clones);
  await anim(dur(700), k => clones.forEach(c => c.s = k));
  if (ep !== SIM.epoch) return;
  phase(`2. Selección: de las ${T`2N = ${2 * N}`} copias se eligen al azar ${T`N = ${N}`}; las demás desaparecen.`);
  const order = SIM.parts.map((_, k) => k);
  for (let k = order.length - 1; k > 0; k--) { const r = Math.floor(Math.random() * (k + 1)); [order[k], order[r]] = [order[r], order[k]]; }
  const keep = new Set(order.slice(0, N));
  SIM.parts.forEach((p, k) => p.sel = keep.has(k));
  await anim(dur(600), () => {});
  if (ep !== SIM.epoch) return;
  await anim(dur(700), k => SIM.parts.forEach(p => { if (!p.sel) p.alpha = 1 - k; }));
  if (ep !== SIM.epoch) return;
  SIM.parts = SIM.parts.filter(p => p.sel);
  SIM.parts.forEach(p => p.sel = false);
  const j = SIM.parts.filter(p => p.type === "A").length, p = pij(N, i, j);
  SIM.gen++;
  const alt = otraSeleccion(N, i, j);
  SIM.hist.unshift({n: SIM.gen, i, j, p, alt, pAlt: pij(N, i, alt)});
  SIM.last = {i, j, p};
  SIM.i = j;
  if (!absorbed()) phase(`3. Nueva generación: quedan ${T`j = ${j}`} genes A, con probabilidad ${T`P_{${i},${j}} = ${f4(p)}`}.`);
  simRender();
}

async function worker() {
  if (SIM.working) return;
  SIM.working = true; simButtons();
  const ep = SIM.epoch;
  while (ep === SIM.epoch && !absorbed() && (SIM.pending > 0 || SIM.playing)) {
    await generation(ep);
    if (ep !== SIM.epoch) return;
    if (SIM.pending > 0) SIM.pending--;
    if (SIM.playing && SIM.pending === 0 && !absorbed()) await anim(dur(450), () => {});
  }
  if (ep !== SIM.epoch) return;
  Object.assign(SIM, {working: false, pending: 0});
  if (absorbed()) SIM.playing = false;
  simButtons();
}
function simPlay() {
  if (absorbed()) return;
  SIM.playing = true; SIM.paused = false;
  simButtons(); worker();
}
function simPause() {
  SIM.paused = true;
  simButtons();
}
function simStep() {
  if (absorbed()) return;
  SIM.playing = false; SIM.paused = false;
  SIM.pending++;
  simButtons(); worker();
}

function simInit() {
  if (SIM.ready) return;
  SIM.ready = true;
  cv = $("sim-canvas"); ctx = cv.getContext("2d");
  simSize();
  window.addEventListener("resize", simSize);
  $("sim-play").onclick = simPlay;
  $("sim-pause").onclick = simPause;
  $("sim-step").onclick = simStep;
  $("sim-reset").onclick = simReset;
  $("sim-tree").addEventListener("click", treeNav);
  $("sim-hist").addEventListener("click", histClick);
  $("sim-n").addEventListener("change", simReset);
  $("sim-i").addEventListener("change", simReset);
  $("sim-speed").addEventListener("input", e => { SIM.speed = +e.target.value; $("sim-speed-val").textContent = "×" + SIM.speed; });
  simReset();
  requestAnimationFrame(loop);
  setInterval(() => { if (performance.now() - lastTick > 40) tick(); }, 25);
}

const VIEWS = [["alg", "Algoritmo"], ["sim", "Simulación"]];
let view = "alg";
function setView(v) {
  view = v;
  $("views").innerHTML = VIEWS.map(([id, label]) =>
    `<button role="tab" data-view="${id}" aria-selected="${id === v}">${label}</button>`).join("");
  $("view-alg").hidden = v !== "alg";
  $("view-sim").hidden = v !== "sim";
  $("ctrl-alg").hidden = v !== "alg";
  if (v === "sim") simInit();
  history.replaceState(null, "", "#" + (v === "sim" ? "simulacion" : current));
}
$("views").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setView(b.dataset.view); });
$("formula").innerHTML = M`Cadena de Markov con $P_{ij} = \binom{2i}{j}\binom{2N-2i}{N-j} \big/ \binom{2N}{N}$, $\; i, j = 0, \dots, N$`;
$("tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) show(b.dataset.id); });

let py = null;
async function init() {
  try {
    py = await loadPyodide();
    $("status").textContent = "Cargando numpy…";
    await py.loadPackage("numpy");
    py.runPython($("py-src").textContent);
    py.runPython($("py-compute").textContent);
    $("status").textContent = `Mostrando N = ${D.N}. Cambia N y pulsa Calcular.`;
    $("run").disabled = false;
  } catch (e) {
    $("status").textContent = `Mostrando N = ${D.N} (precalculado). Sin conexión no se puede calcular otro N.`;
  }
}
async function run() {
  const N = parseInt($("n").value, 10);
  if (!(N >= 2 && N <= 40)) { $("status").textContent = "N debe ser un entero entre 2 y 40."; return; }
  $("run").disabled = true;
  $("status").textContent = `Calculando N = ${N}…`;
  await new Promise(r => setTimeout(r, 30));
  const t0 = performance.now();
  try {
    D = JSON.parse(py.globals.get("compute")(N));
    show(current);
    $("status").textContent = `Mostrando N = ${N} (calculado en ${((performance.now() - t0) / 1000).toFixed(2)} s).`;
  } catch (e) {
    $("status").textContent = "Error: " + e.message.split("\n").filter(Boolean).pop();
  }
  $("run").disabled = false;
}
$("run").onclick = run;
$("n").addEventListener("keydown", e => { if (e.key === "Enter" && !$("run").disabled) run(); });

const h = location.hash.slice(1);
show(TABS.some(t => t[0] === h) ? h : "P");
setView(h === "simulacion" ? "sim" : "alg");
init();
</script>
</body>
</html>
'''



def datos_simulacion():
    """Matrices P de algoritmo.py y coeficientes C(2m, k) para la simulacion (N = 2..N_MAX_SIM)."""
    return {
        "nmax": N_MAX_SIM,
        "P": {N: [[float(f"{p:.15g}") for p in fila] for fila in algoritmo.matriz_transicion(N)]
              for N in range(2, N_MAX_SIM + 1)},
        "C": {n: [str(comb(n, k)) for k in range(n + 1)] for n in range(0, 2 * N_MAX_SIM + 1, 2)},
    }


def generar(salida=None, N=4):
    script = Path(algoritmo.__file__).resolve()
    salida = Path(salida) if salida else CARPETA / "salida_algoritmo.html"
    src = script.read_text(encoding="utf-8")
    if "</script" in src:
        raise ValueError("algoritmo.py contiene '</script', que romperia la pagina")
    src_sin_main = re.sub(r'\nif __name__ == "__main__":[\s\S]*$', "\n", src)

    ns = dict(vars(algoritmo))
    exec(COMPUTE, ns)
    datos = ns["compute"](N)
    sim = json.dumps(datos_simulacion(), separators=(",", ":"))

    page = (PAGE.replace("__N__", str(N))
                .replace("__KATEX__", KATEX.read_text(encoding="utf-8"))
                .replace("__COMPUTE__", COMPUTE)
                .replace("__DATA__", datos)
                .replace("__SIM__", sim)
                .replace("__NMAX__", str(N_MAX_SIM))
                .replace("__PYSRC__", src_sin_main))
    salida.write_text(page, encoding="utf-8")
    return salida


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Genera la pagina HTML de resultados de algoritmo.py.")
    ap.add_argument("-n", type=int, default=4, help="N precalculado en la pagina (por defecto: 4)")
    ap.add_argument("-o", "--salida", help="archivo HTML de salida (por defecto: salida_algoritmo.html)")
    a = ap.parse_args()
    if a.n < 2:
        ap.error("N debe ser >= 2")
    print("Generado:", generar(a.salida, a.n))
