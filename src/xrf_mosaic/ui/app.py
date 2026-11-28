"""Dash UI (M4): four stages — data access, open, calibration, alignment/export.

All stage logic lives in :mod:`xrf_mosaic.ui.logic` (unit-tested without a
browser); this module is the thin Dash wiring plus server-rendered preview
PNG routes. The client holds only the session token (a non-secret
identifier) and small rendering values; credentials never leave the server
(T20: asserted by tests against callback outputs).

Canvas (AGENTS.md: verify UI behavior in a real browser): vanilla JS in an
inline script is the only client code. Drags and keyboard nudges move the
DOM immediately and commit integer-pixel transforms to the server on
release through a hidden ``dcc.Input`` queue — no per-move server traffic,
no callback loops (ui_spec: no drag/zoom feedback loops).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, callback_context, dcc, html, no_update
from flask import Response, request

from .. import __version__
from ..data import load_xrf_lines
from . import logic
from .previews import line_map, spectrum_series, total_map
from .png import write_png
from .session import SessionStore

store = SessionStore()

_IDX_RE = re.compile(r'"index":\s*(\d+)|[A-Za-z-]+-(\d+)\.')


def _idx_from_prop(prop_id: str) -> int | None:
    m = _IDX_RE.search(prop_id)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _spectrum_figure(cube, m, q):
    if m is not None and q is not None:
        x, y = spectrum_series(cube.array, energy=cube.energy, m=m, q=q)
        xlabel = "energy (keV)"
    else:
        x, y = spectrum_series(cube.array)
        xlabel = "channel"
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="lines", fill="tozeroy",
                                 line={"width": 1, "color": "#4ad"}))
    fig.update_layout(margin={"l": 45, "r": 8, "t": 18, "b": 30},
                      xaxis_title=xlabel, yaxis_title="counts", height=170,
                      paper_bgcolor="#1b1b1b", plot_bgcolor="#111",
                      font={"size": 11, "color": "#ddd"})
    return fig


def _tile_row(i: int, token: str, info: dict, cube) -> list:
    """Stage-3 calibration row for one tile (built by the Open callback)."""
    refs = [
        html.Div([
            dcc.Input(id={"type": "ref-c", "index": i, "row": j}, type="number",
                      min=0, step=1, placeholder="channel",
                      style={"width": "6.5rem", "display": "inline-block"}),
            dcc.Input(id={"type": "ref-e", "index": i, "row": j}, type="text",
                      placeholder="keV", style={"width": "6.5rem", "display": "inline-block"}),
        ], style={"display": "inline-block", "margin-right": "1rem"})
        for j in range(4)
    ]
    badges = []
    if info["calibrated"]:
        badges.append(html.Span("calibrated (metadata)", style={"color": "#6c6"}))
    else:
        badges.append(html.Span("NOT calibrated — apply m/q or reference points",
                                style={"color": "#f88"}))
    if not info["has_mask"]:
        badges.append(html.Span("no mask in file → treated as fully acquired",
                                style={"color": "#fc6"}))
    if info["grid_warning"]:
        badges.append(html.Span(info["grid_warning"], style={"color": "#fc6"}))
    return [
        html.Hr(),
        html.Div([
            html.B(f"tile {i} · {info['name']}"),
            html.Span(f"  ({info['shape'][0]}×{info['shape'][1]}×{info['shape'][2]})",
                      style={"color": "#999", "fontSize": "0.85em"}),
            html.Span(" · " + " · ".join([str(b) for b in badges]), style={"fontSize": "0.85em"}),
        ]),
        html.Div([
            html.Img(src=f"/calmap/{token}/{i}.png", style={"maxWidth": "220px",
                                                            "imageRendering": "pixelated"}),
            html.Div([
                html.Div([
                    html.Label("m: "),
                    dcc.Input(id={"type": "cal-m", "index": i}, type="text",
                              value="" if info["m"] is None else f"{info['m']:.10g}",
                              style={"width": "7rem"}),
                    html.Label("  q: "),
                    dcc.Input(id={"type": "cal-q", "index": i}, type="text",
                              value="" if info["q"] is None else f"{info['q']:.10g}",
                              style={"width": "7rem"}),
                ]),
                html.Div("reference points (channel, keV):", style={"margin": "6px 0 2px"}),
                html.Div(refs, style={"marginBottom": "6px"}),
                html.Div([
                    html.Button("Apply calibration", id={"type": "apply-cal", "index": i},
                                n_clicks=0),
                    dcc.Graph(id={"type": "cal-spec", "index": i},
                              figure=_spectrum_figure(cube, info["m"], info["q"]),
                              config={"displayModeBar": False}),
                ], style={"alignItems": "center"}),
                html.Span(id={"type": "cal-status", "index": i},
                          style={"marginLeft": "10px", "color": "#9cf"}),
            ]),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start", "flexWrap": "wrap"}),
    ]


def _alert(text: str, kind: str):
    color = {"good": "#6c6", "bad": "#f88", "warn": "#fc6"}.get(kind, "#ddd")
    return html.Div(text, style={"color": color, "whiteSpace": "pre-wrap"})


def _canvas_children(s, token: str, transforms: dict, zoom: float,
                     selected, ver: int) -> list:
    if not s.align_ready or not s.tiles:
        return []
    kind = "line" if (s.window and s.window[1] is not None) else "total"
    out = []
    for i, t in enumerate(s.tiles):
        tr = transforms.get(str(i), s.transforms.get(i, {}))
        if not tr:
            continue
        h, w = t.counts.shape[0], t.counts.shape[1]
        out.append(html.Img(
            src=f"/tiles/{token}/{i}.png?kind={kind}&v={ver}",
            style={"position": "absolute",
                   "left": tr["x"] * zoom, "top": tr["y"] * zoom,
                   "width": w * zoom, "opacity": tr.get("opacity", 1.0),
                   "display": "block" if tr.get("visible", True) else "none",
                   "cursor": "move", "imageRendering": "pixelated",
                   "outline": "2px solid #4af" if selected == i else "none"},
            **{"data-i": i, "data-x": tr["x"], "data-y": tr["y"],
               "data-w": w, "data-h": h, "data-zoom": zoom},
        ))
    return out


def build_app() -> Dash:
    app = Dash(__name__)
    app.title = "CHNet XRF Mosaic Builder"
    # The canvas JS must run in the PAGE (head), not as a layout child:
    # script elements inserted by the Dash renderer do not execute. The
    # layout is mounted asynchronously, so the head script watches for
    # #canvas with a MutationObserver and binds exactly once.
    app.index_string = (
        '<!DOCTYPE html>\n<html>\n<head>\n'
        '    {%metas%}\n'
        '    <title>{%title%}</title>\n'
        '    {%scripts%}\n'
        '    <style>html, body { margin: 0; background: #111; }</style>\n'
        '    <script>\n' + _CANVAS_JS + '\n    </script>\n'
        '</head>\n<body>\n'
        '    {%app_entry%}\n'
        '    <footer>{%config%}{%renderer%}</footer>\n'
        '</body>\n</html>'
    )
    line_options = [{"label": f"{l['element']} — {l['value']} keV", "value": l["element"]}
                    for l in load_xrf_lines()]
    line_values = {l["element"]: float(l["value"]) for l in load_xrf_lines()}

    app.layout = html.Div([
        dcc.Store(id="token", data=""),
        dcc.Store(id="transforms", data={}),
        dcc.Store(id="window-ver", data=0),
        dcc.Store(id="selected-tile", data=None),
        dcc.Input(id="transform-queue-in", type="text", value="", style={"display": "none"}),

        html.H1("CHNet XRF Mosaic Builder"),
        html.Div(f"v{__version__} · credentials stay server-side · cube/output cap 1 GiB",
                 style={"color": "#888", "marginBottom": "18px"}),

        # ---------------- stage 1: data access ----------------
        html.H2("1 · Data access"),
        html.Div([
            html.Div([
                html.Label("Local directory (server path):"),
                dcc.Input(id="local-dir", type="text", placeholder="/srv/xrf/scans"),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Label("WebDAV URL (PROPFIND Depth:1):"),
                dcc.Input(id="webdav-url", type="text",
                          placeholder="https://dav.example.com/remote.php/dav/files/user/scans/"),
                dcc.Input(id="webdav-user", type="text", placeholder="username (optional)"),
                dcc.Input(id="webdav-pass", type="password", placeholder="password (optional)"),
                dcc.Checklist(id="allow-http", value=[],
                              options=[{"label": "allow plain http (local LAN only)", "value": 1}]),
            ]),
            html.Button("Fetch data", id="fetch-btn", n_clicks=0, style={"marginTop": "8px"}),
        ]),
        html.Div(id="fetch-alert", style={"margin": "8px 0"}),
        html.Div(id="file-list"),

        # ---------------- stage 2: open selected ----------------
        html.H2("2 · Open selected data"),
        html.Div([
            html.Button("Open selected data", id="open-btn", n_clicks=0, disabled=True),
            html.Span(" (remote files download to a server temp dir; per-file errors are listed)",
                      style={"color": "#888", "fontSize": "0.85em"}),
        ]),
        html.Div(id="open-alert", style={"margin": "8px 0"}),
        html.Div(id="cube-list"),

        # ---------------- stage 3: calibration ----------------
        html.H2("3 · Calibration"),
        html.Div([
            html.Span(id="cal-badge", style={"marginRight": "14px", "color": "#6c6"}),
            html.Button("Align maps", id="align-btn", n_clicks=0, disabled=True),
        ]),
        html.Div(id="align-alert", style={"margin": "8px 0"}),
        html.Div(id="cal-rows"),

        # ---------------- stage 4: alignment ----------------
        html.H2("4 · Alignment"),
        html.Div(id="align-note", style={"color": "#fc6"}),
        html.Div([
            html.Div([
                html.Label("tile: "),
                dcc.Dropdown(id="sel-tile", options=[], value=None,
                             style={"display": "inline-block", "width": "260px"}),
            ]),
            html.Div([
                html.Button("←", id="nudge-left", n_clicks=0),
                html.Button("→", id="nudge-right", n_clicks=0),
                html.Button("↑", id="nudge-up", n_clicks=0),
                html.Button("↓", id="nudge-down", n_clicks=0),
                html.Button("rotate 90°", id="rot-btn", n_clicks=0),
                html.Button("flip x", id="flipx-btn", n_clicks=0),
                html.Button("flip y", id="flipy-btn", n_clicks=0),
                html.Button("reset", id="reset-btn", n_clicks=0),
            ], style={"marginTop": "6px"}),
            html.Div([
                html.Label("opacity "),
                html.Div(dcc.Slider(id="opacity", min=0.1, max=1.0, step=0.05, value=1.0),
                         style={"width": "180px", "display": "inline-block"}),
                dcc.Checklist(id="visible", value=[1],
                              options=[{"label": "visible", "value": 1}],
                              style={"display": "inline-block", "marginLeft": "12px"}),
            ], style={"marginTop": "6px", "alignItems": "center"}),
            html.Div([
                html.Label("zoom "),
                html.Div(dcc.Slider(id="zoom", min=0.25, max=2.0, step=0.05, value=1.0),
                         style={"width": "180px", "display": "inline-block"}),
                html.Span("(display only)", style={"color": "#888", "fontSize": "0.85em"}),
            ], style={"marginTop": "6px", "alignItems": "center"}),
        ], style={"marginBottom": "10px"}),
        html.Div(id="canvas", tabIndex=0,
                 style={"position": "relative", "overflow": "auto", "border": "1px solid #444",
                        "width": "100%", "minHeight": "420px", "maxHeight": "640px",
                        "background": "#0d0d0d"}),
        html.Div(id="canvas-status", style={"margin": "6px 0", "color": "#9cf"}),
        html.Div("drag tiles with the mouse; arrow keys nudge the selected tile (Shift = 10 px); "
                 "releases snap to integer pixels. Initial positions are a visual cascade, "
                 "not registration — place tiles exactly.",
                 style={"color": "#888", "fontSize": "0.85em"}),
        html.Div([
            html.Label("preview window: "),
            dcc.Dropdown(id="line-dl", options=line_options,
                         placeholder="total counts (no window)",
                         style={"display": "inline-block", "width": "260px"}),
            dcc.Input(id="win-width", type="number", value=0.02, step=0.005, min=0.001,
                      style={"width": "7rem", "display": "inline-block", "marginLeft": "8px"}),
            html.Span(" keV window", style={"color": "#888", "fontSize": "0.85em"}),
        ], style={"marginTop": "10px"}),

        # ---------------- export ----------------
        html.H2("Export"),
        html.Div([
            dcc.RadioItems(id="out-fmt", value="ome", style={"display": "inline-block"}, options=[
                {"label": " ome", "value": "ome"}, {"label": " npz", "value": "npz"},
                {"label": " h5", "value": "h5"}, {"label": " fits", "value": "fits"}]),
            html.Span(" (fits output = float32)", style={"color": "#888", "fontSize": "0.85em"}),
            dcc.Input(id="out-path", type="text", placeholder="mosaic.ome.tif",
                      style={"width": "26rem", "display": "inline-block", "marginLeft": "12px"}),
            html.Button("Generate mosaic", id="gen-btn", n_clicks=0, disabled=True,
                        style={"marginLeft": "12px"}),
        ], style={"marginTop": "16px"}),
        html.Div(id="export-alert", style={"margin": "8px 0"}),
    ], style={"maxWidth": "1100px", "margin": "0 auto", "padding": "12px",
              "fontFamily": "system-ui, sans-serif", "color": "#eee"})

    # ------------------------------------------------------------------ token
    @app.callback(Output("token", "data"), Input("token", "data"))
    def _issue_token(t):
        if t:
            return no_update
        s, _ = store.get_or_create(None)
        return s.id

    def _session(token):
        return store.get_or_create(token)[0]

    # ---------------------------------------------------------- stage 1: fetch
    @app.callback([Output("fetch-alert", "children"),
                   Output("file-list", "children"),
                   Output("open-btn", "disabled")],
                  [Input("token", "data"),
                   Input("fetch-btn", "n_clicks")],
                  [State("local-dir", "value"), State("webdav-url", "value"),
                   State("webdav-user", "value"), State("webdav-pass", "value"),
                   State("allow-http", "value")])
    def _fetch(token, n, local_dir, webdav_url, webdav_user, webdav_pass, allow_http):
        if not n:
            return no_update, no_update, no_update
        out = logic.fetch_listing(_session(token), local_dir, webdav_url,
                                  webdav_user, webdav_pass, allow_http=bool(allow_http))
        if out["status"] == "error":
            return _alert(out["error"], "bad"), no_update, True
        names = [e["name"] for e in out["entries"]]
        return _alert(f"Listed {len(names)} supported file(s) — metadata only, nothing downloaded.",
                      "good"), \
            [html.Div(f"{len(names)} file(s):"),
             dcc.Checklist(id="file-check", options=names, value=names,
                           style={"maxHeight": "220px", "overflowY": "auto"})], \
            False

    # ---------------------------------------------------------- stage 2: open
    @app.callback([Output("open-alert", "children"),
                   Output("cube-list", "children"),
                   Output("cal-rows", "children"),
                   Output("cal-badge", "children"),
                   Output("align-btn", "disabled")],
                  [Input("token", "data"), Input("open-btn", "n_clicks")],
                  [State("file-check", "value")])
    def _open(token, n, selected):
        if not n:
            return (no_update,) * 5
        s = _session(token)
        out = logic.open_selected(s, selected or [])
        if out["status"] == "error":
            return _alert(out["error"], "bad"), (no_update,) * 4
        rows, cal_rows = [], []
        for i, info in enumerate(out["loaded"]):
            st = logic.tile_state(s, i)
            cal_rows.extend(_tile_row(i, token, st, s.cubes[i]))
            rows.append(html.Div([
                html.B(f"{i}. {info['name']}"),
                html.Span(f"  {info['shape'][0]}×{info['shape'][1]}×{info['shape'][2]} · "
                          f"{'calibrated (metadata)' if info['calibrated'] else 'NOT calibrated'}"
                          + (" · no mask → assumed fully acquired" if not info["has_mask"] else ""),
                          style={"color": "#999"}),
            ]))
        errs = "\n".join(f"- {k}: {v}" for k, v in out["errors"].items())
        alert = _alert(f"Opened {len(out['loaded'])} cube(s)."
                       + (f" Skipped:\n{errs}" if errs else ""),
                       "good" if not errs else "warn")
        ok = logic.all_calibrated(s)
        return alert, rows, cal_rows, ("All calibrated ✓" if ok else "calibration pending…"), \
            not ok

    # ------------------------------------------------- stage 3: apply cal (ALL)
    @app.callback([Output({"type": "cal-status", "index": ALL}, "children"),
                   Output({"type": "cal-spec", "index": ALL}, "figure"),
                   Output("cal-badge", "children"),
                   Output("align-btn", "disabled")],
                  [Input("token", "data"),
                   Input({"type": "apply-cal", "index": ALL}, "n_clicks")],
                  [State({"type": "cal-m", "index": ALL}, "value"),
                   State({"type": "cal-q", "index": ALL}, "value"),
                   State({"type": "ref-c", "index": ALL, "row": ALL}, "value"),
                   State({"type": "ref-e", "index": ALL, "row": ALL}, "value")])
    def _apply_cal(token, triggers, m_vals, q_vals, ref_c, ref_e):
        ctx = callback_context
        fired = [t for t in (ctx.triggered or [])
                 if t["value"] and _idx_from_prop(t["prop_id"]) is not None
                 and "apply-cal" in t["prop_id"]]
        if not fired:
            n = len(m_vals)
            return [no_update] * n, [no_update] * n, no_update, no_update
        i = _idx_from_prop(fired[0]["prop_id"])
        n = len(m_vals)
        s = _session(token)
        # 2-D (index, row) states arrive flattened row-major: i0r0..i0r3, i1r0..
        pairs = list(zip(ref_c[i * 4:(i + 1) * 4], ref_e[i * 4:(i + 1) * 4]))
        out = logic.apply_calibration(s, i, m_vals[i], q_vals[i], pairs)
        statuses, figs = [no_update] * n, [no_update] * n
        if out["status"] == "error":
            statuses[i] = _alert(out["error"], "bad")
        else:
            extra = (f" · max residual {out['residual']:.3g} keV over {out['n_points']} pts"
                     if out.get("residual") is not None else "")
            statuses[i] = html.Span(
                f"m={out['m']:.6g}, q={out['q']:.6g} [{out['provenance']}]{extra}")
            figs[i] = _spectrum_figure(s.cubes[i], s.cal[i]["m"], s.cal[i]["q"])
        ok = logic.all_calibrated(s)
        return statuses, figs, ("All calibrated ✓" if ok else "calibration pending…"), not ok

    # -------------------------------------------------------- stage 3 → 4 gate
    @app.callback([Output("align-alert", "children"),
                   Output("align-note", "children"),
                   Output("canvas-status", "children"),
                   Output("sel-tile", "options"),
                   Output("gen-btn", "disabled"),
                   Output("transforms", "data")],
                  [Input("token", "data"), Input("align-btn", "n_clicks")])
    def _align(token, n):
        if not n:
            return (no_update,) * 6
        s = _session(token)
        out = logic.begin_alignment(s)
        if out["status"] == "error":
            return _alert(out["error"], "bad"), (no_update,) * 5
        transforms = {str(i): dict(t) for i, t in s.transforms.items()}
        opts = [{"label": f"tile {i} · {t['name']}", "value": i} for i, t in enumerate(out["tiles"])]
        return _alert(f"Alignment ready — {len(out['tiles'])} tile(s). {out['pitch_note']}",
                      "good"), \
            out["pitch_note"] + " Initial positions are a cascade, not registration.", \
            "drag to place · arrow keys nudge (Shift = 10 px) · releases snap to integer pixels", \
            opts, False, transforms

    # ------------------------------------------------------- stage 4: controls
    @app.callback([Output("transforms", "data"), Output("canvas-status", "children")],
                  [Input("nudge-left", "n_clicks"), Input("nudge-right", "n_clicks"),
                   Input("nudge-up", "n_clicks"), Input("nudge-down", "n_clicks"),
                   Input("rot-btn", "n_clicks"), Input("flipx-btn", "n_clicks"),
                   Input("flipy-btn", "n_clicks"), Input("reset-btn", "n_clicks"),
                   Input("opacity", "value"), Input("visible", "value"),
                   Input("transform-queue-in", "value")],
                  [State("token", "data"), State("sel-tile", "value"),
                   State("transforms", "data")])
    def _ctl(nl, nr, nu, nd, nrot, nfx, nfy, nreset, opacity, visible, queue,
             token, selected, transforms):
        ctx = callback_context
        if not ctx.triggered:
            return no_update, no_update
        s = _session(token)
        if not s.align_ready:
            return no_update, no_update
        changed = {t["prop_id"].split(".")[0]: t for t in ctx.triggered}

        # queue (drag/keyboard release) carries its own tile index
        if "transform-queue-in" in changed and queue:
            q = json.loads(queue)
            i = int(q["i"])
            if i in s.transforms:
                out = logic.set_transform(s, i, {"x": q["x"], "y": q["y"]})
                if out["status"] == "error":
                    return no_update, _alert(out["error"], "bad")
                t = out["transform"]
                new_transforms = dict(transforms or {})
                new_transforms[str(i)] = t
                return new_transforms, _ctl_status(i, t)
            return no_update, no_update

        if selected is None:
            return no_update, no_update
        i = int(selected)
        cur = s.transforms.get(i)
        if cur is None:
            return no_update, no_update
        patch = {}
        if "nudge-left" in changed: patch = {"x": cur["x"] - 1}
        elif "nudge-right" in changed: patch = {"x": cur["x"] + 1}
        elif "nudge-up" in changed: patch = {"y": cur["y"] - 1}
        elif "nudge-down" in changed: patch = {"y": cur["y"] + 1}
        elif "rot-btn" in changed: patch = {"rot90": (cur["rot90"] + 1) % 4}
        elif "flipx-btn" in changed: patch = {"flip_x": not cur["flip_x"]}
        elif "flipy-btn" in changed: patch = {"flip_y": not cur["flip_y"]}
        elif "reset-btn" in changed:
            patch = {"x": i * logic.CASCADE_STEP, "y": i * logic.CASCADE_STEP,
                     "rot90": 0, "flip_x": False, "flip_y": False}
        elif "opacity" in changed: patch = {"opacity": float(opacity)}
        elif "visible" in changed: patch = {"visible": bool(visible)}
        if not patch:
            return no_update, no_update
        out = logic.set_transform(s, i, patch)
        if out["status"] == "error":
            return no_update, _alert(out["error"], "bad")
        t = out["transform"]
        new_transforms = dict(transforms or {})
        new_transforms[str(i)] = t
        return new_transforms, _ctl_status(i, t)

    # -------------------------------------------- stage 4: window + canvas paint
    @app.callback(Output("window-ver", "data"),
                  [Input("token", "data"), Input("line-dl", "value"), Input("win-width", "value")])
    def _window(token, line, width):
        s = _session(token)
        e = line_values.get(line) if line else None
        out = logic.set_window(s, line, e, float(width) if line else None)
        if out["status"] == "error":
            return no_update
        return s.window_ver

    @app.callback([Output("canvas", "children"),
                   Output("canvas", "data-selected")],
                  [Input("token", "data"), Input("transforms", "data"),
                   Input("zoom", "value"), Input("window-ver", "data"),
                   Input("sel-tile", "value")])
    def _paint(token, transforms, zoom, ver, selected):
        s = _session(token)
        if not s.align_ready:
            return no_update, no_update
        return _canvas_children(s, token, transforms or {}, float(zoom), selected,
                                int(ver or 0)), selected

    # ------------------------------------------------------------------ export
    # The output FORMAT is derived from the output path's extension (the
    # single source of truth — a file named .npz must contain NPZ); the
    # radio items are synced for display only.
    _EXT_FMT = {".ome.tif": "ome", ".ome.tiff": "ome", ".npz": "npz",
                ".h5": "h5", ".hdf5": "h5", ".fits": "fits", ".fit": "fits"}

    @app.callback(Output("out-fmt", "value"), Input("out-path", "value"))
    def _sync_fmt(path):
        if not path:
            return no_update
        ext = Path(path.strip()).suffix.lower()
        return _EXT_FMT.get(ext, no_update)

    @app.callback(Output("export-alert", "children"),
                  [Input("token", "data"), Input("gen-btn", "n_clicks")],
                  [State("out-path", "value")])
    def _generate(token, n, out_path):
        if not n:
            return no_update
        p = (out_path or "").strip() or "mosaic.ome.tif"
        ext = Path(p).suffix.lower()
        if ext not in _EXT_FMT:
            return _alert(f"Unsupported output extension {ext!r} — use "
                          ".ome.tif, .npz, .h5/.hdf5 or .fits/.fit", "bad")
        out = logic.generate_mosaic(_session(token), _EXT_FMT[ext], p)
        if out["status"] == "error":
            return _alert(out["error"], "bad")
        v = out["verification"]
        lines = [f"wrote {out['path']} ({out['file_bytes'] // 1024} KiB)",
                 f"shape {out['shape']} · origin {out['origin_xy']} · max coverage {out['coverage_max']}",
                 "verification: " + ", ".join(
                     f"{k}={'OK' if v[k] else 'FAIL'}" for k in
                     ("counts_exact", "energy_ok", "mask_ok", "total_counts_ok"))]
        if out.get("note"):
            lines.append(out["note"])
        if v["error"]:
            lines.append(f"read-back error: {v['error']}")
        ok_all = all(v[k] for k in ("counts_exact", "energy_ok", "mask_ok", "total_counts_ok"))
        return _alert("\n".join(lines), "good" if ok_all else "warn")

    # ---------------------------------------------------------- preview routes
    @app.server.route("/calmap/<token>/<int:i>.png")
    def _calmap_png(token, i):
        s = store.get(token)
        if s is None or i >= len(s.cubes):
            return Response("not found", status=404)
        return Response(write_png(total_map(s.cubes[i].array)),
                        content_type="image/png", headers={"Cache-Control": "no-store"})

    @app.server.route("/tiles/<token>/<int:i>.png")
    def _tile_png(token, i):
        s = store.get(token)
        if s is None or not s.align_ready or i not in s.transforms:
            return Response("not found", status=404)
        t = s.transforms[i]
        cube = s.cubes[i]
        counts = cube.array
        if t["rot90"]:
            counts = np.rot90(counts, t["rot90"], axes=(0, 1))
        if t["flip_x"]:
            counts = counts[:, ::-1]
        if t["flip_y"]:
            counts = counts[::-1]
        if request.args.get("kind") == "line" and s.window and s.window[1] is not None:
            _, e, w = s.window
            if cube.energy is not None:
                img = line_map(counts, e - w / 2, e + w / 2, energy=cube.energy)
            else:
                img = line_map(counts, e - w / 2, e + w / 2,
                               m=s.cal[i]["m"], q=s.cal[i]["q"])
        else:
            img = total_map(counts)
        return Response(write_png(img), content_type="image/png",
                        headers={"Cache-Control": "no-store"})

    return app


def _ctl_status(i: int, t: dict) -> str:
    flips = "".join(f for f, on in (("x", t["flip_x"]), ("y", t["flip_y"])) if on)
    return (f"tile {i}: x={t['x']} y={t['y']} rot90={t['rot90']} "
            f"flip={flips or '–'} opacity={t['opacity']:.2f}")


def run_jupyter(host: str = "127.0.0.1", port: int = 8050,
                width: str = "100%", height: int = 780) -> Dash:
    """Start the app inline in a notebook (dash 4.5 JupyterDash).

    Rerunning the cell shuts down the previous server on the same
    (host, port) first, so re-execution is safe.
    """
    app = build_app()
    app.run(jupyter_mode="inline", host=host, port=port,
            jupyter_width=width, jupyter_height=height)
    return app


_CANVAS_JS = r"""
(function () {
  function bind() {
    var canvas = document.getElementById('canvas');
    if (!canvas || canvas.dataset.bound === '1') return;
    canvas.dataset.bound = '1';
    var drag = null;
    function zoomOf(img) { return +img.dataset.zoom || 1; }
    function queue(i, x, y) {
      var inp = document.getElementById('transform-queue-in');
      if (!inp) return;
      inp.value = JSON.stringify({i: i, x: x, y: y, n: Date.now()});
      inp.dispatchEvent(new Event('input', {bubbles: true}));
    }
    canvas.addEventListener('pointerdown', function (ev) {
      var img = ev.target.closest ? ev.target.closest('img[data-i]') : null;
      if (!img) return;
      ev.preventDefault();
      drag = {img: img, sx: ev.clientX, sy: ev.clientY,
              x: +img.dataset.x, y: +img.dataset.y, zoom: zoomOf(img)};
    });
    canvas.addEventListener('pointermove', function (ev) {
      if (!drag) return;
      var nx = drag.x + (ev.clientX - drag.sx) / drag.zoom;
      var ny = drag.y + (ev.clientY - drag.sy) / drag.zoom;
      drag.img.style.left = (nx * drag.zoom) + 'px';
      drag.img.style.top = (ny * drag.zoom) + 'px';
    });
    canvas.addEventListener('pointerup', function () {
      if (!drag) return;
      var img = drag.img;
      var nx = Math.round(parseFloat(img.style.left) / drag.zoom);
      var ny = Math.round(parseFloat(img.style.top) / drag.zoom);
      var i = +img.dataset.i;
      var z = drag.zoom;
      drag = null;
      img.dataset.x = nx; img.dataset.y = ny;
      img.style.left = (nx * z) + 'px';
      img.style.top = (ny * z) + 'px';
      queue(i, nx, ny);
    });
    canvas.addEventListener('keydown', function (ev) {
      var sel = canvas.dataset.selected;
      if (sel === undefined || sel === null || sel === '' || sel === 'null') return;
      var img = canvas.querySelector('img[data-i="' + sel + '"]');
      if (!img) return;
      var step = ev.shiftKey ? 10 : 1;
      var dx = 0, dy = 0;
      if (ev.key === 'ArrowLeft') dx = -step;
      else if (ev.key === 'ArrowRight') dx = step;
      else if (ev.key === 'ArrowUp') dy = -step;
      else if (ev.key === 'ArrowDown') dy = step;
      else return;
      ev.preventDefault();
      var zoom = zoomOf(img);
      var nx = +img.dataset.x + dx, ny = +img.dataset.y + dy;
      img.dataset.x = nx; img.dataset.y = ny;
      img.style.left = (nx * zoom) + 'px';
      img.style.top = (ny * zoom) + 'px';
      queue(+img.dataset.i, nx, ny);
    });
  }
  function start() {
    if (!document.body) { document.addEventListener('DOMContentLoaded', start); return; }
    var mo = new MutationObserver(function () { bind(); });
    mo.observe(document.body, {childList: true, subtree: true});
    bind();
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
"""