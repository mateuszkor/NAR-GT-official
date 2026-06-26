"""Live NAR-GT solver dashboard.

Interactive Plotly Dash app that streams the K=30 recurrent computation of a
self-supervised NAR-GT (H4, K30) as it solves a normal-form game. Mirrors the
panels of Figures 5.3/5.4 of the dissertation (per-step GATv2 attention,
per-step strategy, GRU hidden-state PCA trajectory) with a step slider and a
play button so the convergence can be watched live, plus a per-step Nash-gap
readout.

Three ways to specify the game:
  * Presets         -- Rock-Paper-Scissors and the three report games
                       (near-pure 1338, mixed 7410, near-uniform 6683).
  * Random EIS      -- draw a fresh game from the seed-0 EIS test set at a
                       chosen size T.
  * Manual entry    -- pick a size T, then fill a T x T grid for payoff A
                       (zero-sum auto-fills B = -A) or both A and B for a
                       general-sum game. Random / Clear helpers fill the grids.

Run:
    source venv/bin/activate
    python dashboard/app.py
    # open http://127.0.0.1:8050
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `python dashboard/app.py` (sys.path[0] is dashboard/) as well as
# `python -m dashboard.app` by ensuring the repo root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from dashboard.engine import K, available_eis_sizes, load_eis, preset_games, solve

P1_COLOR = "#1f3a93"
P2_COLOR = "#c0392b"

# Sampled recurrent steps shown in the attention strip, matching Figs 5.3/5.4.
SAMPLED_STEPS = [1, 2, 3, 5, 8, 15, 22, 30]


# --------------------------------------------------------------------------- #
# Game construction helpers
# --------------------------------------------------------------------------- #
def rps_eis() -> np.ndarray:
    """Rock-Paper-Scissors, EIS-normalised to Frobenius norm T (as in the report)."""
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=np.float32)
    scale = A.shape[0] / np.linalg.norm(A)
    return np.stack([A * scale, -A * scale])


PRESETS = {
    "rps": ("Rock-Paper-Scissors", lambda: rps_eis()),
    "pure": ("Pick-one game (each player favours a single action)",
             lambda: preset_games()["pure"]),
    "mixed": ("Two-way mix (each player blends two actions)",
              lambda: preset_games()["mixed"]),
    "uniform": ("Spread-out game (play split across many actions)",
                lambda: preset_games()["uniform"]),
}


MANUAL_SIZES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
_CELL = {"width": "50px", "height": "28px", "textAlign": "center",
         "fontFamily": "monospace", "fontSize": "12px", "padding": "0 2px"}
_HDR = {"textAlign": "center", "color": "#888", "fontSize": "11px",
        "fontFamily": "monospace"}


def make_grid(which: str, T: int, values=None):
    """A T x T grid of number inputs with row/column index headers.

    Cell ids are pattern-matching dicts {"type": "cell{A|B}", "r": i, "c": j}
    so the solve callback can read them all at once with ALL.
    """
    children = [html.Div("", style=_HDR)] + [html.Div(str(j), style=_HDR) for j in range(T)]
    for i in range(T):
        children.append(html.Div(str(i), style=_HDR))
        for j in range(T):
            v = 0 if values is None else values[i][j]
            children.append(dcc.Input(
                id={"type": f"cell{which}", "r": i, "c": j},
                type="number", value=v, step="any", style=_CELL))
    return html.Div(children, style={
        "display": "grid", "gridTemplateColumns": f"22px repeat({T}, 52px)",
        "gap": "2px", "alignItems": "center"})


def cells_to_matrix(values, ids, T: int) -> np.ndarray:
    """Reassemble a [T, T] matrix from ALL-gathered cell values and their ids."""
    M = np.zeros((T, T), dtype=np.float32)
    for v, idd in zip(values, ids):
        M[idd["r"], idd["c"]] = float(v) if v not in (None, "") else 0.0
    return M


# --------------------------------------------------------------------------- #
# Figure builders (take a solved trajectory dict + current step k, 1-indexed)
# --------------------------------------------------------------------------- #
def fig_payoff(traj: dict) -> go.Figure:
    A, B = np.array(traj["A"]), np.array(traj["B"])
    m = max(np.abs(A).max(), np.abs(B).max(), 1e-6)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("G1 (P1 payoff)", "G2 (P2 payoff)"),
                        horizontal_spacing=0.15)
    for c, M in enumerate([A, B], start=1):
        fig.add_trace(go.Heatmap(z=M[::-1], colorscale="RdBu", zmid=0, zmin=-m, zmax=m,
                                 showscale=(c == 2), colorbar=dict(len=0.9, x=1.02)),
                      row=1, col=c)
    fig.update_layout(height=240, margin=dict(l=30, r=40, t=30, b=20))
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_attention(traj: dict, k: int) -> go.Figure:
    """Paper-style attention strip (Figs 5.3/5.4): a 2-row x N-column grid of
    head-averaged GATv2 attention masks. Top row P1->P2, bottom row P2->P1,
    columns are the sampled recurrent steps. Self-loop column dropped so each
    cell is T x T (square). One shared colour scale; the column matching the
    current slider step is highlighted."""
    attn = np.array(traj["attn"])                    # [K, 2T, T+1]
    T = traj["T"]
    steps = [s for s in SAMPLED_STEPS if s <= K]
    p1 = attn[:, :T, :T]                             # drop self-loop -> [K, T, T]
    p2 = attn[:, T:, :T]
    vmax = float(max(p1.max(), p2.max(), 1e-6))

    fig = make_subplots(rows=2, cols=len(steps),
                        column_titles=[f"k={s}" for s in steps],
                        horizontal_spacing=0.012, vertical_spacing=0.07)
    blank = np.full((T, T), np.nan)                  # not-yet-reached columns
    for ci, s in enumerate(steps, start=1):
        ki = s - 1
        reached = s <= k
        z1 = p1[ki] if reached else blank
        z2 = p2[ki] if reached else blank
        fig.add_trace(go.Heatmap(z=z1, coloraxis="coloraxis",
                                 hovertemplate="recv %{y}, opp %{x}: %{z:.3f}<extra></extra>"),
                      row=1, col=ci)
        fig.add_trace(go.Heatmap(z=z2, coloraxis="coloraxis",
                                 hovertemplate="recv %{y}, opp %{x}: %{z:.3f}<extra></extra>"),
                      row=2, col=ci)

    fig.update_xaxes(showticklabels=False, ticks="")
    fig.update_yaxes(showticklabels=False, ticks="", autorange="reversed")
    fig.update_yaxes(title_text="P1 → P2", row=1, col=1)
    fig.update_yaxes(title_text="P2 → P1", row=2, col=1)

    fig.update_layout(
        height=430, margin=dict(l=58, r=12, t=78, b=12),
        title=dict(text="Per-step attention  (receiver row, opponent action column)",
                   x=0.5, y=0.97, font=dict(size=14)),
        coloraxis=dict(colorscale="Viridis", cmin=0, cmax=vmax,
                       colorbar=dict(orientation="h", x=0.5, y=1.12, len=0.5,
                                     thickness=12, xanchor="center")))

    # Highlight the current step's column (snap to nearest sampled <= k) and
    # dim the titles of columns not yet reached.
    cur = max([s for s in steps if s <= k], default=steps[0])
    for s, ann in zip(steps, fig.layout.annotations):
        if s == cur:
            ann.text = f"<b>k={s}</b>"
            ann.font = dict(color="#e67e22", size=13)
        elif s > k:
            ann.font = dict(color="#c8c8cc", size=12)
    return fig


def fig_strategy(traj: dict, k: int) -> go.Figure:
    sigma = np.array(traj["sigma"])[k - 1]           # [2, T]
    T = traj["T"]
    x = list(range(T))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("P1 strategy", "P2 strategy"))
    fig.add_trace(go.Bar(x=x, y=sigma[0], marker_color=P1_COLOR), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=sigma[1], marker_color=P2_COLOR), row=1, col=2)
    fig.update_yaxes(range=[0, 1.02], title_text="prob.")
    fig.update_xaxes(title_text="action", dtick=1)
    fig.update_layout(height=260, showlegend=False,
                      margin=dict(l=30, r=20, t=40, b=30),
                      title=dict(text=f"Predicted strategy  ·  k = {k}", x=0.5, font=dict(size=14)))
    return fig


def fig_trajectory(traj: dict, k: int) -> go.Figure:
    sigma = np.array(traj["sigma"])                  # [K, 2, T]
    T = traj["T"]
    ks = np.arange(1, k + 1)                          # reveal only up to step k
    fig = go.Figure()
    for i in range(T):
        shade = 0.4 + 0.5 * i / max(T - 1, 1)
        fig.add_trace(go.Scatter(x=ks, y=sigma[:k, 0, i], mode="lines",
                                 line=dict(color=f"rgba(31,58,147,{shade:.2f})", width=2),
                                 name=f"P1 a{i}", showlegend=False))
    for j in range(T):
        shade = 0.4 + 0.5 * j / max(T - 1, 1)
        fig.add_trace(go.Scatter(x=ks, y=sigma[:k, 1, j], mode="lines",
                                 line=dict(color=f"rgba(192,57,43,{shade:.2f})", width=2, dash="dash"),
                                 name=f"P2 a{j}", showlegend=False))
    fig.add_vline(x=k, line=dict(color="black", width=1.5, dash="dot"))
    fig.update_layout(height=300, margin=dict(l=40, r=20, t=40, b=40),
                      title=dict(text="Per-step strategy trajectory (P1 solid, P2 dashed)",
                                 x=0.5, font=dict(size=14)),
                      xaxis_title="recurrent step k", yaxis_title="predicted action prob.",
                      yaxis_range=[-0.02, 1.02], xaxis_range=[1, K])
    return fig


def fig_pca(traj: dict, k: int) -> go.Figure:
    pca = np.array(traj["pca"])                      # [K, 2T, 2]
    T = traj["T"]
    var = np.array(traj["pca_var"])
    fig = go.Figure()
    for n in range(2 * T):
        is_p1 = n < T
        ai = n if is_p1 else n - T
        shade = 0.45 + 0.5 * ai / max(T - 1, 1)
        rgb = (31, 58, 147) if is_p1 else (192, 57, 43)
        col = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{shade:.2f})"
        pts = pca[:k, n, :]                           # revealed up to k
        fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="lines",
                                 line=dict(color=col, width=1.2),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[pts[-1, 0]], y=[pts[-1, 1]], mode="markers",
                                 marker=dict(color=col, size=13,
                                             symbol="circle" if is_p1 else "triangle-up",
                                             line=dict(color="black", width=0.8)),
                                 name=f"{'P1' if is_p1 else 'P2'} a{ai}",
                                 showlegend=False))
    fig.update_layout(height=300, margin=dict(l=40, r=20, t=40, b=40),
                      title=dict(text=f"GRU hidden state (PCA)  ·  k = {k}", x=0.5, font=dict(size=14)),
                      xaxis_title=f"PC1 ({var[0] * 100:.0f}%)",
                      yaxis_title=f"PC2 ({var[1] * 100:.0f}%)")
    return fig


def fig_gap(traj: dict, k: int) -> go.Figure:
    gap = np.maximum(np.array(traj["gap"]), 1e-6)
    ks = np.arange(1, K + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=gap, mode="lines+markers",
                             line=dict(color="#444", width=2),
                             marker=dict(size=4), showlegend=False))
    fig.add_trace(go.Scatter(x=[k], y=[gap[k - 1]], mode="markers",
                             marker=dict(color="#e67e22", size=12, line=dict(color="black", width=1)),
                             showlegend=False))
    fig.update_layout(height=260, margin=dict(l=50, r=20, t=40, b=40),
                      title=dict(text=f"Nash gap by step  ·  delta = {gap[k - 1]:.5f}",
                                 x=0.5, font=dict(size=14)),
                      xaxis_title="recurrent step k", yaxis_title="Nash gap (log)",
                      yaxis_type="log", xaxis_range=[1, K])
    return fig


def serialize(out: dict) -> dict:
    """Round + listify a solved trajectory for transport in a dcc.Store."""
    return {
        "T": int(out["T"]),
        "A": np.round(out["A"], 4).tolist(),
        "B": np.round(out["B"], 4).tolist(),
        "attn": np.round(out["attn"], 4).tolist(),
        "sigma": np.round(out["sigma"], 5).tolist(),
        "gap": np.round(out["gap"], 6).tolist(),
        "pca": np.round(out["pca"], 3).tolist(),
        "pca_var": np.round(out["pca_var"], 4).tolist(),
    }


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
app = Dash(__name__)
app.title = "NAR-GT live solver"

_card = dict(border="1px solid #ddd", borderRadius="6px", padding="8px", background="white")
_lbl = {"display": "block", "fontWeight": "600", "marginBottom": "6px"}
_btn = {"padding": "6px 12px", "border": "1px solid #cfd2d6", "borderRadius": "5px",
        "background": "white", "cursor": "pointer", "fontSize": "13px"}
_btn_primary = {**_btn, "marginTop": "14px", "background": "#1f3a93", "color": "white",
                "border": "1px solid #1f3a93", "fontWeight": "600", "padding": "8px 18px"}
_grid_card = {"border": "1px solid #ececf0", "borderRadius": "6px", "padding": "10px 12px",
              "background": "#fcfcfd"}
_grid_title = {"fontWeight": "600", "marginBottom": "8px", "fontSize": "13px"}


def info(text):
    """A collapsible 'about this panel' note (native <details>, no callback)."""
    return html.Details(style={"marginBottom": "4px"}, children=[
        html.Summary("ⓘ  What does this show?",
                     style={"cursor": "pointer", "color": "#1f3a93", "fontSize": "12px",
                            "fontWeight": "600"}),
        html.Div(text, style={"color": "#555", "fontSize": "12px", "marginTop": "6px",
                              "lineHeight": "1.5"}),
    ])


def panel(graph_id, text, span=False):
    """A figure card with a toggleable explanation above the graph."""
    style = {**_card, "gridColumn": "1 / span 2"} if span else _card
    return html.Div([info(text), dcc.Graph(id=graph_id)], style=style)


PANEL_INFO = {
    "payoff": "The two payoff matrices. G1 is P1's payoff and G2 is P2's; "
              "entry (i, j) is the payoff when P1 plays action i and P2 plays action j. "
              "The diverging colour scale is centred at zero. For a zero-sum game G2 = -G1.",
    "strategy": "How likely each player is to pick each of their actions, at the current step. "
                "Each player's bars add up to 1. As the model iterates these settle towards a "
                "Nash equilibrium.",
    "attention": "Which opponent actions the model is focusing on, at sampled steps. Top row: "
                 "how each of P1's actions looks at P2's actions; bottom row: P2 looking at P1. "
                 "Brighter means more focus, and all panels share one colour scale. Columns "
                 "fill in as the computation reaches each step, with the current step "
                 "highlighted. The model learns on its own to focus on the actions that matter "
                 "at equilibrium, without being told to.",
    "trajectory": "Each line is the chance of playing one action, traced across all 30 steps "
                  "(P1 solid, P2 dashed). It grows up to the current step (dotted line), so you "
                  "can see when the model settles on its answer.",
    "pca": "A 2D snapshot of the model's internal state for each action, compressed down to a "
           "plane so the path is visible. Circles are P1's actions, triangles are P2's. Each "
           "path grows as the steps advance, and settled actions gather into clusters.",
    "gap": "The Nash gap (exploitability) of the predicted strategy at each step, on a log "
           "scale. Lower is better and 0 is an exact equilibrium. The marker tracks the current "
           "step, so you can watch the gap fall as the processor iterates.",
}

app.layout = html.Div(style={"fontFamily": "system-ui, sans-serif", "maxWidth": "1400px",
                              "margin": "0 auto", "padding": "16px", "background": "#f6f7f9"},
    children=[
        html.H2("NAR-GT — watch a neural network solve a game"),
        html.P("Pick a game below and watch the model refine its answer over 30 steps "
               "until it reaches a Nash equilibrium: a pair of strategies where neither "
               "player can do better by changing their own.",
               style={"color": "#555", "marginTop": "-6px", "maxWidth": "820px"}),

        # ---- controls ----
        html.Div(style={"display": "flex", "alignItems": "stretch", "padding": "0",
                        **{k: v for k, v in _card.items() if k != "padding"}}, children=[
            # left sidebar: game source selector
            html.Div(style={"width": "200px", "flexShrink": 0, "padding": "14px 16px",
                            "borderRight": "1px solid #e6e7ea", "background": "#fbfbfc",
                            "borderRadius": "6px 0 0 6px"}, children=[
                html.Div("Game source", style={"fontWeight": "700", "marginBottom": "12px",
                                                "fontSize": "14px"}),
                dcc.RadioItems(id="mode", value="preset",
                               options=[{"label": " Preset", "value": "preset"},
                                        {"label": " Random EIS", "value": "random"},
                                        {"label": " Manual entry", "value": "manual"}],
                               labelStyle={"display": "block", "marginBottom": "10px",
                                           "cursor": "pointer"}),
            ]),
            # right content: active mode's controls
            html.Div(style={"flex": 1, "padding": "14px 18px"}, children=[
                # preset controls
                html.Div(id="preset-box", children=[
                    html.Label("Preset game", style=_lbl),
                    dcc.Dropdown(id="preset", value="pure", clearable=False,
                                 options=[{"label": lbl, "value": key}
                                          for key, (lbl, _) in PRESETS.items()],
                                 style={"width": "360px"}),
                ]),
                # random controls
                html.Div(id="random-box", children=[
                    html.Label("Game size (actions per player)", style=_lbl),
                    html.Div(style={"display": "flex", "gap": "12px", "alignItems": "center"},
                             children=[
                        dcc.Dropdown(id="eis-size", clearable=False,
                                     options=[{"label": f"T = {t}", "value": t}
                                              for t in available_eis_sizes()],
                                     value=(available_eis_sizes() or [5])[0],
                                     style={"width": "120px"}),
                        html.Button("Draw random game", id="draw", n_clicks=0, style=_btn),
                    ]),
                    html.Div("The model was trained on 5-action games, so sizes above 5 "
                             "are harder for it and its answers get rougher.",
                             style={"color": "#888", "fontSize": "12px", "marginTop": "8px"}),
                ]),
                # manual controls
                html.Div(id="manual-box", children=[
                    # toolbar
                    html.Div(style={"display": "flex", "gap": "14px", "alignItems": "center",
                                    "flexWrap": "wrap", "marginBottom": "12px"}, children=[
                        html.Span("Size T", style={"fontWeight": "600"}),
                        dcc.Dropdown(id="manual-T", clearable=False, value=3,
                                     options=[{"label": f"{t} x {t}", "value": t}
                                              for t in MANUAL_SIZES],
                                     style={"width": "92px"}),
                        dcc.Checklist(id="zero-sum",
                                      options=[{"label": " zero-sum (B = -A)", "value": "zs"}],
                                      value=["zs"], style={"marginLeft": "4px"}),
                        html.Div(style={"flex": 1}),  # spacer pushes helpers right
                        html.Button("Random", id="random-manual", n_clicks=0, style=_btn),
                        html.Button("Clear", id="clear-manual", n_clicks=0, style=_btn),
                    ]),
                    # payoff grids
                    html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap"},
                             children=[
                        html.Div(style=_grid_card, children=[
                            html.Div("A  (P1 payoff)", style=_grid_title),
                            html.Div(id="grid-A")]),
                        html.Div(id="grid-B-wrap", style=_grid_card, children=[
                            html.Div("B  (P2 payoff)", style=_grid_title),
                            html.Div(id="grid-B")]),
                    ]),
                    html.Button("Solve game", id="solve-manual", n_clicks=0, style=_btn_primary),
                ]),
            ]),
        ]),

        html.Div(id="status", style={"margin": "10px 2px", "color": "#333", "fontWeight": "600"}),

        # ---- step control ----
        html.Div(style={"display": "flex", "gap": "16px", "alignItems": "center", **_card}, children=[
            html.Button("Play", id="play", n_clicks=0, style={"width": "80px"}),
            html.Div(style={"flex": 1}, children=[
                dcc.Slider(id="step", min=1, max=K, step=1, value=K,
                           marks={1: "1", 8: "8", 15: "15", 22: "22", 30: "30"},
                           tooltip={"placement": "bottom", "always_visible": False}),
            ]),
            dcc.Interval(id="ticker", interval=350, disabled=True),
        ]),

        # ---- figures ----
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px",
                        "marginTop": "12px"}, children=[
            panel("g-payoff", PANEL_INFO["payoff"]),
            panel("g-strategy", PANEL_INFO["strategy"]),
            panel("g-attention", PANEL_INFO["attention"], span=True),
            panel("g-trajectory", PANEL_INFO["trajectory"]),
            panel("g-pca", PANEL_INFO["pca"]),
            panel("g-gap", PANEL_INFO["gap"], span=True),
        ]),

        dcc.Store(id="traj"),
        dcc.Store(id="prefill"),
    ])


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
@app.callback(
    Output("preset-box", "style"), Output("random-box", "style"), Output("manual-box", "style"),
    Input("mode", "value"))
def toggle_inputs(mode):
    show, hide = {"display": "block"}, {"display": "none"}
    return (show if mode == "preset" else hide,
            show if mode == "random" else hide,
            show if mode == "manual" else hide)


def build_payoffs(trigger, mode, eis_size, manual_T, zero_sum,
                  a_vals, a_ids, b_vals, b_ids, preset_key):
    """Resolve the active input into (payoffs [2,T,T], label). Pure -- no Dash
    context -- so the dispatch can be unit-tested. Raises on bad manual input."""
    if trigger == "draw" or (mode == "random" and trigger is None):
        T = int(eis_size)
        games = load_eis(T)
        idx = int(np.random.randint(games.shape[0]))
        return games[idx], f"Random game  ·  {T} actions per player"
    if trigger == "solve-manual":
        T = int(manual_T)
        A = cells_to_matrix(a_vals, a_ids, T)
        zs = "zs" in (zero_sum or [])
        B = -A if zs else cells_to_matrix(b_vals, b_ids, T)
        kind = "zero-sum" if zs else "general-sum"
        return np.stack([A, B]).astype(np.float32), f"Your game  ·  {T} actions per player  ·  {kind}"
    lbl, builder = PRESETS[preset_key]
    return np.asarray(builder(), dtype=np.float32), lbl


@app.callback(
    Output("traj", "data"), Output("status", "children"), Output("step", "value"),
    Input("preset", "value"), Input("draw", "n_clicks"), Input("solve-manual", "n_clicks"),
    State("mode", "value"), State("eis-size", "value"),
    State("manual-T", "value"), State("zero-sum", "value"),
    State({"type": "cellA", "r": ALL, "c": ALL}, "value"),
    State({"type": "cellA", "r": ALL, "c": ALL}, "id"),
    State({"type": "cellB", "r": ALL, "c": ALL}, "value"),
    State({"type": "cellB", "r": ALL, "c": ALL}, "id"),
    prevent_initial_call=False)
def compute(preset_key, _draw, _solve_clicks, mode, eis_size, manual_T, zero_sum,
            a_vals, a_ids, b_vals, b_ids):
    try:
        payoffs, label = build_payoffs(ctx.triggered_id, mode, eis_size, manual_T,
                                       zero_sum, a_vals, a_ids, b_vals, b_ids, preset_key)
    except Exception as exc:  # surface input errors to the user
        return no_update, html.Span(f"Input error: {exc}", style={"color": "#c0392b"}), no_update

    out = solve(payoffs)
    status = (f"{label}   |   how far from equilibrium (Nash gap): "
              f"{out['gap_final']:.5f}  —  0 is perfect, lower is better")
    return serialize(out), status, K


@app.callback(
    Output("grid-A", "children"), Output("grid-B", "children"),
    Input("manual-T", "value"), Input("prefill", "data"))
def build_grids(manual_T, prefill):
    T = int(manual_T or 3)
    A = (prefill or {}).get("A")
    B = (prefill or {}).get("B")
    if A is not None and len(A) != T:
        A = None
    if B is not None and len(B) != T:
        B = None
    return make_grid("A", T, A), make_grid("B", T, B)


@app.callback(Output("grid-B-wrap", "style"), Input("zero-sum", "value"))
def toggle_b_grid(zero_sum):
    return {"display": "none"} if "zs" in (zero_sum or []) else {"display": "block"}


@app.callback(
    Output("prefill", "data"),
    Input("clear-manual", "n_clicks"), Input("random-manual", "n_clicks"),
    State("manual-T", "value"), prevent_initial_call=True)
def set_prefill(_clear, _random, manual_T):
    T = int(manual_T or 3)
    if ctx.triggered_id == "clear-manual":
        zeros = [[0] * T for _ in range(T)]
        return {"A": zeros, "B": zeros}
    # Random EIS-normalised zero-sum game (B = -A), Frobenius norm T.
    g = np.random.randn(T, T).astype(np.float32)
    g *= T / np.linalg.norm(g)
    return {"A": np.round(g, 3).tolist(), "B": np.round(-g, 3).tolist()}


@app.callback(
    Output("ticker", "disabled"), Output("play", "children"),
    Input("play", "n_clicks"), State("ticker", "disabled"))
def toggle_play(n, disabled):
    if not n:
        return True, "Play"
    return (False, "Pause") if disabled else (True, "Play")


@app.callback(Output("step", "value", allow_duplicate=True),
              Input("ticker", "n_intervals"), State("step", "value"),
              prevent_initial_call=True)
def advance(_n, step):
    return 1 if (step or K) >= K else step + 1


@app.callback(
    Output("g-payoff", "figure"), Output("g-attention", "figure"),
    Output("g-strategy", "figure"), Output("g-trajectory", "figure"),
    Output("g-pca", "figure"), Output("g-gap", "figure"),
    Input("step", "value"), Input("traj", "data"))
def render(step, traj):
    if not traj:
        return [go.Figure()] * 6
    k = int(step or K)
    return (fig_payoff(traj), fig_attention(traj, k), fig_strategy(traj, k),
            fig_trajectory(traj, k), fig_pca(traj, k), fig_gap(traj, k))


if __name__ == "__main__":
    app.run(debug=True, port=8050)
