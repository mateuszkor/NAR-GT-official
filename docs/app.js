"use strict";

// ---------------------------------------------------------------------------
// NAR-GT static dashboard. Loads precomputed trajectories (built by
// dashboard/build_static.py) and animates them with Plotly.js. No server.
// ---------------------------------------------------------------------------

const P1 = "31,58,147";   // rgb for Player 1 (blue)
const P2 = "192,57,43";   // rgb for Player 2 (red)
const PLOT_CFG = { responsive: true, displayModeBar: false };

const state = {
  manifest: null,
  game: null,      // currently loaded game JSON
  k: 30,
  K: 30,
  playing: false,
  timer: null,
};

const $ = (id) => document.getElementById(id);
const p1Shade = (i, T) => `rgba(${P1},${(0.45 + 0.5 * i / Math.max(T - 1, 1)).toFixed(2)})`;
const p2Shade = (i, T) => `rgba(${P2},${(0.45 + 0.5 * i / Math.max(T - 1, 1)).toFixed(2)})`;

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
async function init() {
  state.manifest = await (await fetch("data/manifest.json")).json();
  state.K = state.manifest.K;
  $("step").max = state.K;

  buildGroupSelect();
  bindControls();
  await loadGame(state.manifest.groups[0].games[0].id,
                 state.manifest.groups[0].games[0].label);
}

function buildGroupSelect() {
  const gsel = $("group-select");
  gsel.innerHTML = "";
  state.manifest.groups.forEach((g, i) => {
    const o = document.createElement("option");
    o.value = i; o.textContent = g.label;
    gsel.appendChild(o);
  });
  populateGameSelect(0);
}

function populateGameSelect(groupIdx) {
  const group = state.manifest.groups[groupIdx];
  const sel = $("game-select");
  sel.innerHTML = "";
  group.games.forEach((game) => {
    const o = document.createElement("option");
    o.value = game.id; o.textContent = game.label;
    sel.appendChild(o);
  });
}

function bindControls() {
  $("group-select").addEventListener("change", (e) => {
    populateGameSelect(+e.target.value);
    const g = currentGameEntry();
    loadGame(g.id, g.label);
  });
  $("game-select").addEventListener("change", () => {
    const g = currentGameEntry();
    loadGame(g.id, g.label);
  });
  $("shuffle").addEventListener("click", shuffle);
  document.querySelectorAll('input[name="src"]').forEach((r) =>
    r.addEventListener("change", onSourceChange));
  $("step").addEventListener("input", (e) => { setStep(+e.target.value); });
  $("play").addEventListener("click", togglePlay);
}

function currentGameEntry() {
  const gi = +$("group-select").value;
  const id = $("game-select").value;
  return state.manifest.groups[gi].games.find((g) => g.id === id);
}

// "Presets" radio -> first group; "Random examples" -> first random group.
function onSourceChange(e) {
  const wantPreset = e.target.value === "preset";
  const idx = state.manifest.groups.findIndex((g) =>
    wantPreset ? g.key === "preset" : g.key !== "preset");
  $("group-select").value = idx;
  populateGameSelect(idx);
  const g = currentGameEntry();
  loadGame(g.id, g.label);
}

function shuffle() {
  // Pick a random game from a random "random" group, switch the selects to it.
  const randGroups = state.manifest.groups
    .map((g, i) => ({ g, i })).filter((x) => x.g.key !== "preset");
  const pick = randGroups[Math.floor(Math.random() * randGroups.length)];
  const game = pick.g.games[Math.floor(Math.random() * pick.g.games.length)];
  document.querySelector('input[name="src"][value="random"]').checked = true;
  $("group-select").value = pick.i;
  populateGameSelect(pick.i);
  $("game-select").value = game.id;
  loadGame(game.id, game.label);
}

async function loadGame(id, label) {
  stopPlay();
  state.game = await (await fetch(`data/games/${id}.json`)).json();
  state.label = label;
  setStep(state.K, true);          // jump to final step on load
  renderStatic();
  renderStep();
}

// ---------------------------------------------------------------------------
// Step control
// ---------------------------------------------------------------------------
function setStep(k, silent) {
  state.k = Math.max(1, Math.min(state.K, k));
  $("step").value = state.k;
  $("step-label").textContent = `step ${state.k} / ${state.K}`;
  if (!silent) renderStep();
}

function togglePlay() { state.playing ? stopPlay() : startPlay(); }

function startPlay() {
  state.playing = true;
  $("play").textContent = "Pause";
  if (state.k >= state.K) setStep(1);
  state.timer = setInterval(() => {
    if (state.k >= state.K) { stopPlay(); return; }
    setStep(state.k + 1);
  }, 320);
}

function stopPlay() {
  state.playing = false;
  $("play").textContent = "Play";
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
function renderStatic() {
  const g = state.game;
  $("status").textContent =
    `${state.label}  ·  how far from equilibrium (Nash gap): ` +
    `${g.gap_final.toFixed(5)} — 0 is perfect, lower is better`;
  renderPayoff();
}

function renderStep() {
  renderStrategy();
  renderAttention();
  renderTrajectory();
  renderPCA();
  renderGap();
}

// --- Payoffs: G1 | gap | G2 as one heatmap -------------------------------
function renderPayoff() {
  const g = state.game, T = g.T;
  const A = g.A, B = g.B;
  let m = 1e-6;
  for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
    m = Math.max(m, Math.abs(A[i][j]), Math.abs(B[i][j]));
  }
  const z = [];
  for (let i = 0; i < T; i++) {
    z.push([...A[i], NaN, ...B[i]]);
  }
  const trace = {
    z, type: "heatmap", colorscale: "RdBu", zmid: 0, zmin: -m, zmax: m,
    showscale: true, colorbar: { len: 0.9, thickness: 12 },
    hovertemplate: "row %{y}, col %{x}: %{z:.2f}<extra></extra>",
  };
  const layout = {
    height: 250, margin: { l: 20, r: 20, t: 36, b: 20 },
    xaxis: { showticklabels: false, ticks: "", zeroline: false },
    yaxis: { autorange: "reversed", showticklabels: false, ticks: "", zeroline: false },
    annotations: [
      annot((T - 1) / 2, "G1 (P1 payoff)"),
      annot(T + 1 + (T - 1) / 2, "G2 (P2 payoff)"),
    ],
  };
  Plotly.react("g-payoff", [trace], layout, PLOT_CFG);

  function annot(x, text) {
    return { x, y: 1.0, yref: "paper", xref: "x", yanchor: "bottom",
             text, showarrow: false, font: { size: 12, color: "#333" } };
  }
}

// --- Strategy: two bar charts (P1 | P2) at step k ------------------------
function renderStrategy() {
  const g = state.game, T = g.T, k = state.k;
  const s = g.sigma[k - 1];   // [2, T]
  const x = [...Array(T).keys()];
  const t1 = { x, y: s[0], type: "bar", marker: { color: `rgb(${P1})` },
               xaxis: "x", yaxis: "y" };
  const t2 = { x, y: s[1], type: "bar", marker: { color: `rgb(${P2})` },
               xaxis: "x2", yaxis: "y2" };
  const layout = {
    height: 260, showlegend: false,
    grid: { rows: 1, columns: 2, pattern: "independent" },
    margin: { l: 36, r: 16, t: 40, b: 34 },
    yaxis: { range: [0, 1.02], title: "prob." },
    yaxis2: { range: [0, 1.02] },
    xaxis: { dtick: 1, title: "action" },
    xaxis2: { dtick: 1, title: "action" },
    title: { text: `Predicted strategy · step ${k}`, x: 0.5, font: { size: 14 } },
    annotations: [
      subTitle(0.19, "P1 strategy"), subTitle(0.81, "P2 strategy"),
    ],
  };
  Plotly.react("g-strategy", [t1, t2], layout, PLOT_CFG);

  function subTitle(x, text) {
    return { x, y: 1.0, xref: "paper", yref: "paper", yanchor: "bottom",
             text, showarrow: false, font: { size: 12 } };
  }
}

// --- Attention: 2 row-bands x N step blocks, one composite heatmap -------
function renderAttention() {
  const g = state.game, T = g.T, k = state.k;
  const steps = g.sampled_steps, n = steps.length;
  let vmax = 1e-6;
  for (let si = 0; si < n; si++)
    for (let r = 0; r < T; r++) for (let c = 0; c < T; c++)
      vmax = Math.max(vmax, g.attn_p1[si][r][c], g.attn_p2[si][r][c]);

  const W = n * T + (n - 1);          // block width T, 1-col NaN separators
  const H = 2 * T + 1;                // P1 band, gap row, P2 band
  const z = Array.from({ length: H }, () => Array(W).fill(NaN));
  const cur = Math.max(...steps.filter((s) => s <= k));
  for (let si = 0; si < n; si++) {
    if (steps[si] > k) continue;      // not reached yet -> stays blank
    const c0 = si * (T + 1);
    for (let r = 0; r < T; r++)
      for (let c = 0; c < T; c++) {
        z[r][c0 + c] = g.attn_p1[si][r][c];
        z[T + 1 + r][c0 + c] = g.attn_p2[si][r][c];
      }
  }
  const trace = {
    z, type: "heatmap", colorscale: "Viridis", zmin: 0, zmax: vmax,
    colorbar: { orientation: "h", y: 1.18, x: 0.5, len: 0.5, thickness: 12 },
    hovertemplate: "%{z:.3f}<extra></extra>",
  };
  const annotations = steps.map((s, si) => {
    const reached = s <= k;
    const color = s === cur ? "#e67e22" : (reached ? "#333" : "#c8c8cc");
    return { x: si * (T + 1) + (T - 1) / 2, y: 1.0, xref: "x", yref: "paper",
             yanchor: "bottom", text: s === cur ? `<b>k=${s}</b>` : `k=${s}`,
             showarrow: false, font: { size: 12, color } };
  });
  annotations.push(rowLabel((T - 1) / 2, "P1 → P2"));
  annotations.push(rowLabel(T + 1 + (T - 1) / 2, "P2 → P1"));

  // Highlight box around the current step's column band.
  const c0 = steps.indexOf(cur) * (T + 1);
  const shapes = [{
    type: "rect", xref: "x", yref: "y",
    x0: c0 - 0.5, x1: c0 + T - 0.5, y0: -0.5, y1: H - 0.5,
    line: { color: "#e67e22", width: 2 }, fillcolor: "rgba(0,0,0,0)",
  }];
  const layout = {
    height: 430, margin: { l: 64, r: 12, t: 78, b: 12 },
    xaxis: { showticklabels: false, ticks: "", zeroline: false, range: [-0.5, W - 0.5] },
    yaxis: { autorange: "reversed", showticklabels: false, ticks: "", zeroline: false },
    title: { text: "Per-step attention (receiver row, opponent action column)",
             x: 0.5, y: 0.99, font: { size: 14 } },
    annotations, shapes,
  };
  Plotly.react("g-attention", [trace], layout, PLOT_CFG);

  function rowLabel(y, text) {
    return { x: -0.012, y, xref: "paper", yref: "y", xanchor: "right",
             text, showarrow: false, font: { size: 12, color: "#333" } };
  }
}

// --- Strategy trajectory: per-action lines revealed up to k --------------
function renderTrajectory() {
  const g = state.game, T = g.T, k = state.k;
  const xs = [];
  for (let s = 1; s <= k; s++) xs.push(s);
  const traces = [];
  for (let i = 0; i < T; i++) {
    traces.push({ x: xs, y: g.sigma.slice(0, k).map((st) => st[0][i]),
                  mode: "lines", line: { color: p1Shade(i, T), width: 2 },
                  hoverinfo: "skip" });
  }
  for (let j = 0; j < T; j++) {
    traces.push({ x: xs, y: g.sigma.slice(0, k).map((st) => st[1][j]),
                  mode: "lines", line: { color: p2Shade(j, T), width: 2, dash: "dash" },
                  hoverinfo: "skip" });
  }
  const layout = {
    height: 300, showlegend: false, margin: { l: 44, r: 16, t: 40, b: 40 },
    title: { text: "Per-step strategy (P1 solid, P2 dashed)", x: 0.5, font: { size: 14 } },
    xaxis: { title: "step", range: [1, state.K] },
    yaxis: { title: "probability", range: [-0.02, 1.02] },
    shapes: [{ type: "line", x0: k, x1: k, yref: "paper", y0: 0, y1: 1,
               line: { color: "black", width: 1.5, dash: "dot" } }],
  };
  Plotly.react("g-trajectory", traces, layout, PLOT_CFG);
}

// --- PCA: hidden-state paths revealed up to k ----------------------------
function renderPCA() {
  const g = state.game, T = g.T, k = state.k;
  const traces = [];
  for (let nNode = 0; nNode < 2 * T; nNode++) {
    const isP1 = nNode < T;
    const ai = isP1 ? nNode : nNode - T;
    const color = isP1 ? p1Shade(ai, T) : p2Shade(ai, T);
    const xs = [], ys = [];
    for (let s = 0; s < k; s++) { xs.push(g.pca[s][nNode][0]); ys.push(g.pca[s][nNode][1]); }
    traces.push({ x: xs, y: ys, mode: "lines", line: { color, width: 1.2 },
                  hoverinfo: "skip" });
    traces.push({ x: [xs[xs.length - 1]], y: [ys[ys.length - 1]], mode: "markers",
                  marker: { color, size: 12,
                            symbol: isP1 ? "circle" : "triangle-up",
                            line: { color: "black", width: 0.8 } },
                  hoverinfo: "skip" });
  }
  const v = g.pca_var;
  const layout = {
    height: 300, showlegend: false, margin: { l: 44, r: 16, t: 40, b: 40 },
    title: { text: "Model internal state (2D view)", x: 0.5, font: { size: 14 } },
    xaxis: { title: `dim 1 (${(v[0] * 100).toFixed(0)}%)` },
    yaxis: { title: `dim 2 (${(v[1] * 100).toFixed(0)}%)` },
  };
  Plotly.react("g-pca", traces, layout, PLOT_CFG);
}

// --- Nash gap vs step ----------------------------------------------------
function renderGap() {
  const g = state.game, k = state.k;
  const xs = [], ys = [];
  for (let s = 0; s < state.K; s++) { xs.push(s + 1); ys.push(Math.max(g.gap[s], 1e-6)); }
  const line = { x: xs, y: ys, mode: "lines+markers",
                 line: { color: "#444", width: 2 }, marker: { size: 4 },
                 hovertemplate: "step %{x}: %{y:.5f}<extra></extra>" };
  const dot = { x: [k], y: [Math.max(g.gap[k - 1], 1e-6)], mode: "markers",
                marker: { color: "#e67e22", size: 12, line: { color: "black", width: 1 } },
                hoverinfo: "skip" };
  const layout = {
    height: 260, showlegend: false, margin: { l: 56, r: 16, t: 40, b: 40 },
    title: { text: `Nash gap by step · ${Math.max(g.gap[k - 1], 1e-6).toFixed(5)}`,
             x: 0.5, font: { size: 14 } },
    xaxis: { title: "step", range: [1, state.K] },
    yaxis: { title: "Nash gap (log)", type: "log" },
  };
  Plotly.react("g-gap", [line, dot], layout, PLOT_CFG);
}

init();
