"""Dash UI (M4): four stages — data access, open, calibration, alignment/export.

All stage logic lives in :mod:`xrf_mosaic.ui.logic` (unit-tested without a
browser); this module is the thin Dash wiring plus server-rendered preview
PNG routes. The client holds only the session token (a non-secret
identifier) and small rendering values; credentials never leave the server
(T20: asserted by tests against callback outputs).

Canvas (docs/AGENTS.md: verify UI behavior in a real browser): vanilla JS in an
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
from flask import Response, request, send_file

from .. import __version__
from ..data import load_xrf_lines
from . import logic
from .cmaps import cmap_lut
from .favicon import FAVICON_DATA_URI
from .previews import line_map, spectrum_series, total_map, total_map_raw
from .png import write_png
from .session import SessionStore

store = SessionStore()

_IDX_RE = re.compile(r'"index":\s*(\d+)|[A-Za-z-]+-(\d+)\.')

# INFN palette: #4196B4 light-blue top bar, #002A48 dark blue for text inside
# the light inputs (user-requested 2026-11-29); #ddd for labels that sit on
# the dark page background (dcc.Checklist/RadioItems label text, which
# inherits the component's own text token instead of the page color).
_ACCENT = "#4196B4"
_INPUT_TEXT = "#002A48"
_LBL = {"color": "#ddd"}
# uniform toolbar buttons: same box, centered content, so the rotation icons
# line up with the text buttons (2026-12-01c)
_TOOL_BTN = {"height": "28px", "display": "inline-flex", "alignItems": "center",
             "padding": "0 8px"}

# bottom-of-stage-5 download buttons: look like buttons, act as links
_DL_BTN = {"display": "inline-block", "padding": "6px 14px", "marginRight": "10px",
           "border": "1px solid #2a5", "borderRadius": "6px", "background": "#123",
           "color": "#7f7", "textDecoration": "none", "fontSize": "0.95em"}
_DL_BTN_OFF = {"display": "inline-block", "padding": "6px 14px", "marginRight": "10px",
               "border": "1px solid #444", "borderRadius": "6px", "background": "#111",
               "color": "#666", "textDecoration": "none", "fontSize": "0.95em",
               "pointerEvents": "none"}

_CMAPS = [
    {"label": "grey (white max, black min)", "value": "greys_r"},
    {"label": "jet", "value": "Jet"},
    {"label": "viridis", "value": "Viridis"},
]

# Stage headers are dbc.Accordion headers (dash-bootstrap, 2026-12-01).


def _svg_data_uri(inner: str, size: int = 20, stroke: str = "#1c1c1c") -> str:
    """Tiny inline icon as an img data-URI (stdlib only, no assets)."""
    from urllib.parse import quote
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
           f'viewBox="0 0 24 24" fill="none" stroke="{stroke}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>')
    return "data:image/svg+xml;charset=utf-8," + quote(svg, safe="")


# Rotate icons with arrows (lucide rotate-cw / rotate-ccw paths). 16px with a
# light stroke: the img is a separate document, so no currentColor — a dark
# stroke on the dark button was the old "invisible/misaligned" look.
_ROT_CW = _svg_data_uri(
    '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
    size=16, stroke="#d7e1ea")
_ROT_CCW = _svg_data_uri(
    '<path d="M3 12a9 9 0 1 0 9-9c-2.52 0-4.93 1-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
    size=16, stroke="#d7e1ea")


def _selected_list(selected) -> list:
    """sel-tile value -> list of tile indices (multi-select, 2026-12-01)."""
    if selected is None:
        return []
    vals = selected if isinstance(selected, (list, tuple, set)) else [selected]
    out = []
    for v in vals:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    return out

# XRF line list, shared by both pickers (stage-3 reference points, stage-4
# preview window); loaded once at import.
_LINES = load_xrf_lines()
_LINE_OPTIONS = [{"label": f"{l['element']} — {l['value']} keV", "value": l["element"]}
                 for l in _LINES]
_LINE_VALUES = {l["element"]: float(l["value"]) for l in _LINES}


def _num(v):
    """Input value -> float or None (empty/None/NaN -> None)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f  # NaN -> None


def _idx_from_prop(prop_id: str) -> int | None:
    m = _IDX_RE.search(prop_id)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _spectrum_figure(cube, m, q, adc: bool = False):
    # adc=True: raw channel axis (2026-12-01d) — redo a bad calibration by
    # reading peak channels off the raw spectrum
    if adc:
        x, y = spectrum_series(cube.array)
        xlabel = "channel (ADC)"
    elif m is not None and q is not None:
        x, y = spectrum_series(cube.array, energy=cube.energy, m=m, q=q)
        xlabel = "energy (keV)"
    else:
        x, y = spectrum_series(cube.array)
        xlabel = "channel"
    # go.Scatter (SVG), not Scattergl: WebGL canvases do not render in
    # sandboxed Jupyter iframes until clicked; <=1000 points is cheap as SVG.
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", fill="tozeroy",
                               line={"width": 1, "color": "#4ad"}))
    fig.update_layout(margin={"l": 45, "r": 8, "t": 18, "b": 30},
                      xaxis_title=xlabel, yaxis_title="counts", height=170,
                      paper_bgcolor="#1b1b1b", plot_bgcolor="#111",
                      font={"size": 11, "color": "#ddd"})
    return fig


def _map_figure(img2d, cmap: str = "greys_r", logb: bool = True,
                vmin=None, vmax=None) -> go.Figure:
    """Interactive total-counts map: zoomable heatmap with colorbar.

    ``img2d`` is the block-summed (count-conserving) 2-D map; ``vmin``/
    ``vmax`` are user bounds in COUNTS (converted to the log axis when
    ``logb`` is on). The default grey scale is white max / black min.
    """
    z = np.asarray(img2d, dtype=np.float64)
    if logb:
        z = np.log10(z + 1.0)
    if vmin is not None and vmax is not None and vmin > vmax:
        vmin, vmax = vmax, vmin  # be forgiving on swapped bounds
    if logb:
        vmin = np.log10(vmin + 1.0) if vmin is not None else None
        vmax = np.log10(vmax + 1.0) if vmax is not None else None
    title = "log10(counts+1)" if logb else "counts"
    fig = go.Figure(go.Heatmap(
        z=z, text=np.asarray(img2d), colorscale=cmap, zmin=vmin, zmax=vmax,
        colorbar={"title": {"text": title, "side": "right"}, "thickness": 10},
        hovertemplate="x:%{x} · y:%{y}<br>counts: %{text}<extra></extra>",
        xgap=0, ygap=0))
    fig.update_layout(height=300, margin={"l": 48, "r": 8, "t": 8, "b": 30},
                      xaxis_title="x (px)", yaxis_title="y (px)",
                      paper_bgcolor="#1b1b1b", plot_bgcolor="#111",
                      font={"size": 11, "color": "#ddd"})
    return fig


def _overlap_figure(map_a, map_b, a_name: str, b_name: str, roi: list,
                    full_overlap: list, zoom: int, window_desc: str) -> go.Figure:
    """Side-by-side native-resolution crops of two tiles' overlap region
    (Inspect overlap). ``map_a``/``map_b`` are 2-D float arrays of the same
    shape; unacquired pixels are NaN, which the heatmaps render as empty
    (transparent) cells.
    """
    h, w = np.asarray(map_a).shape
    a = np.asarray(map_a, dtype=float)
    b = np.asarray(map_b, dtype=float)
    diff = a - b
    # symmetric color scale centred on zero; m guards all-NaN/zero diffs
    m = float(np.nanmax(np.abs(diff))) if diff.size else 1.0
    if not np.isfinite(m) or m == 0.0:
        m = 1.0
    # explicit row domains so the colorbars (len/y fractions of the plot
    # area) land exactly on their own row (2026-12-03)
    fig = go.Figure([
        go.Heatmap(z=a, x=[0, w], y=[0, h],
                   colorbar={"thickness": 10, "len": 0.34, "y": 0.845,
                                "ticks": "", "showticklabels": False},
                   hovertemplate=("x:%{x} · y:%{y}<br>"
                                  "counts: %{z:.1f}<extra></extra>"),
                   name=a_name),
        go.Heatmap(z=b, x=[0, w], y=[0, h], xaxis="x2", yaxis="y2",
                   colorbar={"thickness": 10, "len": 0.34, "y": 0.5,
                                "ticks": "", "showticklabels": False},
                   hovertemplate=("x:%{x} · y:%{y}<br>"
                                  "counts: %{z:.1f}<extra></extra>"),
                   name=b_name),
        go.Heatmap(z=diff, x=[0, w], y=[0, h], xaxis="x3", yaxis="y3",
                   colorscale="RdBu_r", zmin=-m, zmax=m,
                   colorbar={"thickness": 10, "len": 0.34, "y": 0.155,
                                "ticks": "", "showticklabels": False},
                   hovertemplate=("x:%{x} · y:%{y}<br>"
                                  "A-B: %{z:.1f}<extra></extra>"),
                   name="diff"),
    ])
    x0, y0, fw, fh = full_overlap
    fig.update_layout(
        grid={"rows": 3, "columns": 1},
        yaxis={"domain": [0.69, 1.0]},
        yaxis2={"domain": [0.345, 0.655]},
        yaxis3={"domain": [0.0, 0.31]},
        annotations=[
            {"text": f"tile A — {a_name}", "xref": "x domain",
             "yref": "y domain", "x": 0.5, "y": 0.95, "xanchor": "center",
             "yanchor": "top", "showarrow": False,
             "font": {"size": 12, "color": "#8cf"}},
            {"text": f"tile B — {b_name}", "xref": "x2 domain",
             "yref": "y2 domain", "x": 0.5, "y": 0.95, "xanchor": "center",
             "yanchor": "top", "showarrow": False,
             "font": {"size": 12, "color": "#fc8"}},
            {"text": "difference (A − B)", "xref": "x3 domain",
             "yref": "y3 domain", "x": 0.5, "y": 0.95, "xanchor": "center",
             "yanchor": "top", "showarrow": False,
             "font": {"size": 12, "color": "#f9a8d4"}},
        ],
        title=(f"overlap {fw}×{fh} px @ canvas ({x0},{y0}) · "
               f"cropped {w}×{h} px (zoom {zoom}×) · {window_desc}"),
        height=760,
        margin={"l": 60, "r": 60, "t": 60, "b": 50},
        paper_bgcolor="#1b1b1b", plot_bgcolor="#111",
        font={"size": 11, "color": "#ddd"},
    )
    return fig


def _match_id(prop_id: str, rtype: str) -> dict | None:
    """Pattern id from a triggered prop_id -> {'index': i[, 'row': j]}.

    Dash 2.x serializes pattern ids as JSON ('{"index":0,"type":"ref-add"}.n_clicks');
    the legacy hyphenated form ('ref-add-3.n_clicks') is still accepted.
    """
    base = prop_id.split(".")[0]
    if base.startswith("{"):
        try:
            d = json.loads(base)
        except ValueError:
            return None
        if not isinstance(d, dict) or d.get("type") != rtype or not isinstance(d.get("index"), int):
            return None
        out = {"index": d["index"]}
        if isinstance(d.get("row"), int):
            out["row"] = d["row"]
        return out
    if rtype == "ref-del":
        m = re.match(r"^ref-del-(\d+)-(\d+)$", base)
        if m:
            return {"index": int(m.group(1)), "row": int(m.group(2))}
        return None
    m = re.match(rf"^{re.escape(rtype)}-(\d+)$", base)
    if not m:
        return None
    return {"index": int(m.group(1))}


def _ref_rows(i: int, pts: list) -> list:
    """Rendered reference-point chips (each deletable) for tile i."""
    if not pts:
        return html.Span("no points yet",
                         style={"color": "#666", "fontSize": "0.85em"})
    chips = []
    for j, (c, e) in enumerate(pts):
        chips.append(html.Div([
            html.Span(f"{c} → {e} keV  ", style={"color": "#cfc"}),
            html.Button("✕", id={"type": "ref-del", "index": i, "row": j},
                        n_clicks=0, style={"padding": "0 8px", "fontSize": "0.85em"}),
        ], style={"display": "inline-block", "margin": "0 10px 2px 0"}))
    return chips


def _tile_row(i: int, info: dict, cube,
              cmap: str = "greys_r", logb: bool = True, vmin=None, vmax=None) -> list:
    """Stage-3 calibration row for one tile (built by the Open callback)."""
    badges = []
    # pattern-matched so _apply_cal can flip the badge after Apply
    # (the row itself is static; request 2026-12-01c)
    badge_id = {"type": "cal-tile-badge", "index": i}
    if info["calibrated"]:
        badges.append(html.Span("calibrated (metadata)", id=badge_id,
                                style={"color": "#6c6"}))
    else:
        badges.append(html.Span("NOT calibrated — apply m/q or reference points",
                                id=badge_id, style={"color": "#f88"}))
    if not info["has_mask"]:
        badges.append(html.Span("no mask in file → treated as fully acquired",
                                style={"color": "#fc6"}))
    if info["grid_warning"]:
        badges.append(html.Span(info["grid_warning"], style={"color": "#fc6"}))
    return [
        html.Hr(),
        # Badges are real HTML children (flex row), never str()'d: str() on a
        # Dash component leaks its repr into the page (seen in the field).
        html.Div([
            html.B(f"tile {i} · {info['name']}"),
            html.Span(f"({info['shape'][0]}×{info['shape'][1]}×{info['shape'][2]})",
                      style={"color": "#999", "fontSize": "0.85em"}),
            html.Span("·", style={"fontSize": "0.85em"}),
            *badges,
        ], style={"display": "flex", "flexWrap": "wrap", "alignItems": "baseline",
                  "columnGap": "0.6em", "rowGap": "2px"}),
        html.Div([
            # Interactive map (plotly heatmap): zoom/pan, colorbar, hover
            # shows exact block-summed counts. Replaces the static PNG.
            dcc.Graph(id={"type": "cal-map", "index": i},
                      figure=_map_figure(total_map_raw(cube.array), cmap, logb, vmin, vmax),
                      config={"displayModeBar": True, "displaylogo": False,
                              "scrollZoom": True},
                      style={"width": "320px", "flexShrink": "0"}),
            html.Div([
                html.Div([
                    html.Label("m: "),
                    dcc.Input(id={"type": "cal-m", "index": i}, type="text",
                              value="" if info["m"] is None else f"{info['m']:.10g}",
                              style={"width": "7rem", "color": _INPUT_TEXT}),
                    html.Label("  q: "),
                    dcc.Input(id={"type": "cal-q", "index": i}, type="text",
                              value="" if info["q"] is None else f"{info['q']:.10g}",
                              style={"width": "7rem", "color": _INPUT_TEXT}),
                ]),
                html.Div("reference points (channel, keV) — add at least 2, then Apply:",
                         style={"margin": "6px 0 2px"}),
                html.Div([
                    # text (not type=number): the number spinner painted a
                    # stray "-" and made the field unusable, esp. on tab
                    # (2026-12-01 report fig 2)
                    dcc.Input(id={"type": "ref-c-in", "index": i}, type="text",
                              inputMode="numeric", placeholder="channel",
                              style={"width": "6.5rem", "display": "inline-block",
                                     "color": _INPUT_TEXT}),
                    # Searchable line picker (built-in menu search: type "Pb"
                    # inside the dropdown -> pick a line -> its keV fills the
                    # input right of it). The separate "search element" text
                    # field was redundant and removed (request 2026-12-01).
                    dcc.Dropdown(id={"type": "ref-line-dl", "index": i},
                                 options=_LINE_OPTIONS,
                                 placeholder="search line (e.g. Pb)",
                                 style={"display": "inline-block", "width": "190px",
                                        "marginLeft": "4px"}),
                    dcc.Input(id={"type": "ref-e-in", "index": i}, type="text",
                              placeholder="keV",
                              style={"width": "6.5rem", "display": "inline-block",
                                     "marginLeft": "6px", "color": _INPUT_TEXT}),
                    html.Button("add point", id={"type": "ref-add", "index": i}, n_clicks=0),
                    html.Button("clear", id={"type": "ref-clear", "index": i}, n_clicks=0),
                ], style={"marginBottom": "4px", "alignItems": "center",
                          "flexWrap": "wrap", "rowGap": "4px"}),
                # minHeight reserves one chip row: adding reference points (chips appear as
                # text) must not push the rows below (layout shift, 2026-11-30).
                html.Div(id={"type": "ref-rows", "index": i},
                         style={"marginBottom": "4px", "minHeight": "30px"}),
                dcc.Store(id={"type": "ref-points", "index": i}, data=[]),
                html.Div([
                    html.Button("Apply calibration", id={"type": "apply-cal", "index": i},
                                n_clicks=0),
                    # raw-ADC x-axis toggle: read peak channels off the raw
                    # spectrum to redo a bad calibration (2026-12-01d)
                    dcc.Checklist(id={"type": "spec-ax", "index": i}, value=[],
                                  options=[{"label": "asse x = ADC (canali grezzi)",
                                            "value": "adc"}],
                                  labelStyle=_LBL,
                                  style={"display": "inline-block", "marginLeft": "10px"}),
                    dcc.Graph(id={"type": "cal-spec", "index": i},
                              figure=_spectrum_figure(cube, info["m"], info["q"]),
                              config={"displayModeBar": False}),
                ], style={"alignItems": "center"}),
                # block + minHeight: the status text appearing after Apply must not add a new
                # line and shift the rows below (layout shift, 2026-11-30).
                html.Span(id={"type": "cal-status", "index": i},
                          style={"marginLeft": "10px", "color": "#9cf",
                                 "display": "block", "minHeight": "1.4em"}),
            ]),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start", "flexWrap": "wrap"}),
    ]


def _alert(text: str, kind: str):
    color = {"good": "#6c6", "bad": "#f88", "warn": "#fc6"}.get(kind, "#ddd")
    return html.Div(text, style={"color": color, "whiteSpace": "pre-wrap"})


def _canvas_children(s, token: str, transforms: dict, zoom: float,
                     selected, ver: int, cmap: str = "greys_r") -> list:
    if not s.align_ready or not s.tiles:
        return []
    sel = _selected_list(selected)
    kind = "line" if (s.window and s.window[1] is not None) else "total"
    out = []
    for i, t in enumerate(s.tiles):
        tr = transforms.get(str(i), s.transforms.get(i, {}))
        if not tr:
            continue
        h, w = t.counts.shape[0], t.counts.shape[1]
        if tr.get("rot90", 0) % 2:
            h, w = w, h  # rot90 swaps the pixel dims; the img box must follow
        extra = f"&cmap={cmap}" if cmap and cmap != "greys_r" else ""
        # &t= : the PNG content depends on rot/flip (server-side), and the
        # browser never re-requests an img whose src did not change
        tver = f"{tr['rot90']}{int(tr['flip_x'])}{int(tr['flip_y'])}"
        out.append(html.Img(
            src=f"/tiles/{token}/{i}.png?kind={kind}&v={ver}{extra}&t={tver}",
            style={"position": "absolute",
                   "left": tr["x"] * zoom, "top": tr["y"] * zoom,
                   "width": w * zoom, "height": h * zoom,
                   "opacity": tr.get("opacity", 1.0),
                   "display": "block" if tr.get("visible", True) else "none",
                   "cursor": "move", "imageRendering": "pixelated",
                   "zIndex": int(tr.get("z", 0)),
                   "outline": "2px solid #4af" if i in sel else "none"},
            **{"data-i": i, "data-x": tr["x"], "data-y": tr["y"],
               "data-w": w, "data-h": h, "data-zoom": zoom},
        ))
    return out


# Stage header pill for the native <details> accordions (styling lives
# inline: no Bootstrap CSS available in the Jupyter iframe).
_STAGE_HDR = {
    "display": "inline-block", "backgroundColor": "#dfe7ee", "color": "#0b2233",
    "padding": "4px 14px", "borderRadius": "6px", "fontWeight": 600,
    "cursor": "pointer", "userSelect": "none", "marginBottom": "10px",
}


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
        f'    <link rel="icon" type="image/png" href="{FAVICON_DATA_URI}">\n'
        '    <title>{%title%}</title>\n'
        '    {%scripts%}\n'
        '    <style>'
        'html, body { margin: 0; background: #111; }'
        # Text inside light inputs: INFN dark blue (user request 2026-11-29);
        # !important beats Dash's later-in-document default input color.
        # Dash 2.11 mounts under #react-entry-point (there is no #root).
        '#react-entry-point input, #react-entry-point select, '
        '#react-entry-point textarea { color: ' + _INPUT_TEXT + ' !important; }'
        # Dash 4.5 dcc.Dropdown (react-select): the selected value used to
        # render near-white text on the white control — force dark text
        # (readability rule, 2026-12-01). Document-level on purpose: the
        # options menu is portaled to <body>, outside #react-entry-point.
        '.dash-dropdown, .dash-dropdown-value, .dash-dropdown-value-item, '
        '.dash-dropdown-search input { color: ' + _INPUT_TEXT + ' !important; }'
        '.dash-dropdown-placeholder { color: #5a6b7a !important; }'
        '.dash-dropdown-option { color: ' + _INPUT_TEXT + ' !important; }'
        '.dash-dropdown-option:hover, .dash-dropdown-option:focus { '
        'background-color: #cfe2ee !important; }'
        '.dash-dropdown-option[data-state="selected"], '
        '.dash-dropdown-option[aria-selected="true"] { '
        'background-color: #a5c9e0 !important; }'
        '.dash-dropdown-clear, .dash-dropdown-action-button { color: #445 !important; }'
        # Stage cards: light borders separate the accordions (2026-12-01d)
        'details { border: 1px solid #2b3641; border-radius: 10px; background: #151a20;'
        ' padding: 0 14px 14px; margin-bottom: 12px; }'
        'summary { list-style: none; }'
        'summary::-webkit-details-marker { display: none; }'
        # Rotating chevron, CSS-only: no layout change (2026-12-01d)
        'summary::before { content: "\\25B8"; display: inline-block; margin-right: 6px;'
        ' transition: transform 0.15s ease; }'
        'details[open] > summary::before { transform: rotate(90deg); }'
        # Toolbar buttons: dark, uniform, visible focus
        'button { background: #1e2630; color: #dde5ec; border: 1px solid #35424f;'
        ' border-radius: 6px; padding: 3px 10px; cursor: pointer; }'
        'button:hover { background: #27313d; border-color: #4a5a6a; }'
        'button:active { background: #102a3a; }'
        'button:focus-visible { outline: 2px solid ' + _ACCENT + '; outline-offset: 1px; }'
        # INFN blue on the native controls (sliders, checkboxes, radios)
        'input[type=range], input[type=checkbox], input[type=radio] { accent-color: ' + _ACCENT + '; }'
        # Dash 4.5 dcc.Slider (Radix) fills from the --Dash-Fill-Interactive-Strong
# CSS var (higher-specificity rules, loaded after this <style>): retheme the
# var itself at :root instead of fighting specificity
        ':root { --Dash-Fill-Interactive-Strong: ' + _ACCENT + '; }'
        'body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;'
        ' font-size: 14px; }'
        '</style>\n'
        '    <script>\n' + _CANVAS_JS + '\n    </script>\n'
        '</head>\n<body>\n'
        '    {%app_entry%}\n'
        '    <footer>{%config%}{%renderer%}</footer>\n'
        '</body>\n</html>'
    )

    app.layout = html.Div([
        # INFN light-blue top bar (matches xrf-visualizer navbar accent)
        html.Div([
            html.Span("CHNet XRF Mosaic Builder",
                      style={"fontWeight": 700, "fontSize": "1.15rem"}),
            html.Span(f"v{__version__} · MA-XRF tile mosaics",
                      style={"opacity": 0.85}),
        ], style={"backgroundColor": _ACCENT, "color": "#002A48",
                  "display": "flex", "justifyContent": "space-between",
                  "alignItems": "center", "flexWrap": "wrap", "columnGap": "10px",
                  "padding": "8px 16px", "marginBottom": "12px"}),
        html.Div([
        dcc.Store(id="token", data="", storage_type="session"),
        dcc.Store(id="transforms", data={}),
        dcc.Store(id="window-ver", data=0),
        dcc.Store(id="selected-tile", data=None),
        dcc.Input(id="transform-queue-in", type="text", value="", style={"display": "none"}),
        dcc.Input(id="select-queue-in", type="text", value="", style={"display": "none"}),

        html.Div("credentials stay server-side · cube/output cap 1 GiB",
                 style={"color": "#888", "marginBottom": "18px"}),

        # Five collapsible stages as native <details>/<summary> (2026-12-01:
        # dbc.Accordion's Bootstrap CSS/JS does not load in the Jupyter
        # iframe, so the headers were dead — native details needs no
        # external assets and works everywhere). All open by default; the
        # dcc.Loading spinner covers the list while a stage callback runs.
        dcc.Loading(
        html.Div([
        html.Details([
            html.Summary("1 · Data access", style=_STAGE_HDR),
            html.Div([
                html.Div([
                    html.Label("Local directory (server path)", style=_LBL),
                dcc.Input(id="local-dir", type="text", placeholder="/srv/xrf/scans"),
            ], style={"marginBottom": "8px"}),
            html.Div([
                html.Label("WebDAV URL (PROPFIND Depth:1):"),
                dcc.Input(id="webdav-url", type="text",
                          placeholder="https://dav.example.com/remote.php/dav/files/user/scans/"),
                dcc.Input(id="webdav-user", type="text", placeholder="username (optional)"),
                dcc.Input(id="webdav-pass", type="password", placeholder="password (optional)"),
                dcc.Checklist(id="allow-http", value=[],
                              options=[{"label": "allow plain http (local LAN only)", "value": 1}],
                              labelStyle=_LBL),
            ]),
            html.Button("Fetch data", id="fetch-btn", n_clicks=0, style={"marginTop": "8px"}),
        ]),
        html.Div(id="fetch-alert", style={"margin": "8px 0"}),
        html.Div(id="file-list"),
        dcc.Checklist(id="file-check", options=[], value=[],
                      labelStyle=_LBL,
                      style={"maxHeight": "220px", "overflowY": "auto"}),
            # really frees RAM: drops opened cubes (numpy arrays), calibration,
            # transforms, window, credentials from the session (2026-12-01d)
            html.Button("Free memory", id="clear-mem-btn", n_clicks=0,
                        title="frees opened cubes, calibrations, transforms and "
                              "credentials from RAM",
                        style={"marginTop": "10px"}),
            ], open=True),

        # ---------------- stage 2: open selected ----------------
        html.Details([
            html.Summary("2 · Open selected data", style=_STAGE_HDR),
            html.Div([
            html.Button("Open selected data", id="open-btn", n_clicks=0, disabled=True),
            html.Span(" (remote files download to a server temp dir; per-file errors are listed)",
                      style={"color": "#888", "fontSize": "0.85em"}),
        ]),
        html.Div(id="open-alert", style={"margin": "8px 0"}),
        html.Div(id="cube-list"),
            ], open=True),

        # ---------------- stage 3: calibration ----------------
        html.Details([
            html.Summary("3 · Calibration", style=_STAGE_HDR),
            html.Div([
            html.Span(id="cal-badge", style={"marginRight": "14px", "color": "#6c6"}),
            html.Button("Align maps", id="align-btn", n_clicks=0, disabled=True),
        ]),
        # Shared map display controls (apply to every tile map below)
        html.Div([
            html.Label("map: "),
            dcc.Dropdown(id="map-cmap", value="greys_r", options=_CMAPS,
                         style={"display": "inline-block", "width": "240px"}),
            dcc.Checklist(id="map-log", value=[1],
                          options=[{"label": "log counts", "value": 1}],
                          labelStyle=_LBL,
                          style={"display": "inline-block", "marginLeft": "12px"}),
            html.Label("  min "),
            dcc.Input(id="map-min", type="number", min=0, placeholder="auto",
                      style={"width": "6rem", "display": "inline-block"}),
            html.Label("  max "),
            dcc.Input(id="map-max", type="number", min=0, placeholder="auto",
                      style={"width": "6rem", "display": "inline-block"}),
            html.Span("(min/max in counts)", style={"color": "#888", "fontSize": "0.85em"}),
        ], style={"margin": "8px 0", "alignItems": "center"}),
        # one reserved line: an Align error text appearing here must not push
        # the calibration rows below (layout shift, request 2026-11-30)
        html.Div(id="align-alert", style={"margin": "8px 0", "minHeight": "1.4em"}),
        html.Div(id="cal-rows"),
            ], open=True),

        # ---------------- stage 4: alignment ----------------
        html.Details([
            html.Summary("4 · Alignment", style=_STAGE_HDR),
            html.Div(id="align-note", style={"color": "#fc6"}),
        html.Div([
            html.Div([
                html.Label("tile (ctrl/shift+click on canvas to multi-select): "),
                dcc.Dropdown(id="sel-tile", options=[], value=None, multi=True,
                             style={"display": "inline-block", "width": "260px"}),
            ]),
            html.Div([
                # _TOOL_BTN: uniform box so icons and text align (2026-12-01c)
                html.Button("←", id="nudge-left", n_clicks=0, style=_TOOL_BTN),
                html.Button("→", id="nudge-right", n_clicks=0, style=_TOOL_BTN),
                html.Button("↑", id="nudge-up", n_clicks=0, style=_TOOL_BTN),
                html.Button("↓", id="nudge-down", n_clicks=0, style=_TOOL_BTN),
                # rotation with arrow icons (2026-12-01); fixed 16px box so the
                # icons align with the text buttons (2026-12-01d)
                html.Button(html.Img(src=_ROT_CW, alt="",
                                     style={"display": "block", "width": "16px", "height": "16px"}),
                            id="rot-cw-btn", n_clicks=0,
                            title="gira 90° orario", style=_TOOL_BTN),
                html.Button(html.Img(src=_ROT_CCW, alt="",
                                     style={"display": "block", "width": "16px", "height": "16px"}),
                            id="rot-ccw-btn", n_clicks=0,
                            title="gira 90° antiorario", style=_TOOL_BTN),
                html.Button("flip x", id="flipx-btn", n_clicks=0, style=_TOOL_BTN),
                html.Button("flip y", id="flipy-btn", n_clicks=0, style=_TOOL_BTN),
                # z-order of the selected tile(s) (2026-12-01); English
                # labels requested 2026-12-01g
                html.Button("▲ Move Up", id="z-up-btn", n_clicks=0, style=_TOOL_BTN,
                            title="bring to front"),
                html.Button("▼ Move Down", id="z-down-btn", n_clicks=0, style=_TOOL_BTN,
                            title="send to back"),
                html.Button("reset", id="reset-btn", n_clicks=0, style=_TOOL_BTN),
            ], style={"marginTop": "6px"}),
            html.Div([
                html.Label("opacity "),
                html.Div(dcc.Slider(id="opacity", min=0.1, max=1.0, step=0.05, value=1.0),
                         style={"width": "180px", "display": "inline-block"}),
                dcc.Checklist(id="visible", value=[1],
                              options=[{"label": "visible", "value": 1}],
                              labelStyle=_LBL,
                              style={"display": "inline-block", "marginLeft": "12px"}),
            ], style={"marginTop": "6px", "alignItems": "center"}),
            html.Div([
                html.Label("zoom "),
                html.Div(dcc.Slider(id="zoom", min=0.25, max=2.0, step=0.05, value=1.0),
                         style={"width": "180px", "display": "inline-block"}),
                html.Span("(display only)", style={"color": "#888", "fontSize": "0.85em"}),
            ], style={"marginTop": "6px", "alignItems": "center"}),
            html.Div([
                html.Label("colormap "),
                dcc.Dropdown(id="canvas-cmap", value="greys_r", options=_CMAPS,
                             style={"display": "inline-block", "width": "240px"}),
            ], style={"marginTop": "6px", "alignItems": "center"}),
        ], style={"marginBottom": "10px"}),
        html.Div(id="canvas", tabIndex=0,
                 # zIndex:0 makes the canvas a stacking context: a tile sent
                 # "sotto" (negative z) stays ABOVE the canvas background and
                 # only goes under the other tiles (2026-12-01c)
                 style={"position": "relative", "overflow": "auto", "zIndex": 0,
                        "border": "1px solid #444",
                        "width": "100%", "minHeight": "420px", "maxHeight": "640px",
                        "background": "#0d0d0d"}),
        html.Div(id="canvas-status", style={"margin": "6px 0", "color": "#9cf"}),
        html.Div("drag tiles with the mouse; click selects, ctrl/shift+click multi-selects; "
                 "arrow keys nudge the selected tile(s) (Shift = 10 px); "
                 "releases snap to integer pixels. Initial positions are a visual cascade, "
                 "not registration — place tiles exactly.",
                 style={"color": "#888", "fontSize": "0.85em"}),
        # preview window controls sit right under the placement hint so the
        # line/keV picker stays visually close to the canvas it previews.
        html.Div([
            html.Label("preview window: "),
            # searchable line picker (built-in menu search, 2026-12-01c):
            # type an element (e.g. "Pb") inside the dropdown to filter,
            # pick a line -> its keV fills the free keV field below; the keV
            # field stays hand-editable (e.g. 11.52333). The separate "search
            # element" text field was redundant and removed.
            dcc.Dropdown(id="line-dl", options=_LINE_OPTIONS, searchable=True,
                         placeholder="total counts (no window)",
                         style={"display": "inline-block", "width": "260px",
                                 "marginLeft": "8px"}),
            html.Label("  keV: "),
            dcc.Input(id="win-center", type="text",
                      placeholder="keV (libero, es. 11.52333)",
                      style={"width": "8rem", "display": "inline-block",
                             "color": _INPUT_TEXT}),
            dcc.Input(id="win-width", type="number", value=0.02, step=0.005, min=0.001,
                      style={"width": "6rem", "display": "inline-block", "marginLeft": "8px"}),
            html.Span(" keV window (± half-width around the center)",
                      style={"color": "#888", "fontSize": "0.85em"}),
        ], style={"marginTop": "10px", "alignItems": "center"}),

        # ---------------- stage 4: registration (phase2 M3) ------------------
        # Optimise placing: M1 pair matching + M2 graph solve -> a PURE
        # proposal (tiles never move until "Apply proposal" is pressed);
        # single Undo for the last applied Optimise; Inspect overlap:
        # native-resolution plotly view of two tiles' overlap.
        html.Div([
            html.Div([
                html.Label("optimise placing: ", style=_LBL),
                dcc.Dropdown(id="opt-scope", value="selected",
                             options=[{"label": "selected tile",
                                       "value": "selected"},
                                      {"label": "all tiles", "value": "all"}],
                             style={"display": "inline-block",
                                    "width": "130px"}),
                html.Label("  anchor: ", style=_LBL),
                dcc.Dropdown(id="opt-anchor", value=0,
                             options=[{"label": "tile 0", "value": 0}],
                             style={"display": "inline-block", "width": "160px"}),
                html.Label("  search: ", style=_LBL),
                dcc.Dropdown(id="opt-radius", value=32,
                             options=[{"label": f"+/-{r} px", "value": r}
                                      for r in (16, 32, 64, 128)],
                             style={"display": "inline-block", "width": "90px"}),
                html.Button("Optimise placing", id="opt-btn", n_clicks=0,
                            style={"marginLeft": "10px"}),
                html.Span(" — x/y only: rotation & flips stay manual",
                          style={"color": "#888", "fontSize": "0.85em"}),
            ], style={"marginTop": "10px", "alignItems": "center"}),
            html.Div([
                html.Button("Apply proposal", id="opt-apply", n_clicks=0,
                            disabled=True),
                html.Button("Undo", id="undo-btn", n_clicks=0, disabled=True,
                            style={"marginLeft": "8px"}),
                html.Span(" — Apply moves the tiles as proposed; Undo "
                          "reverts the last applied Optimise (a manual "
                          "placement edit disables it)",
                          style={"color": "#888", "fontSize": "0.85em",
                                 "marginLeft": "8px"}),
            ], style={"marginTop": "8px", "alignItems": "center"}),
            html.Div(id="opt-status",
                     style={"margin": "8px 0", "whiteSpace": "pre-wrap"}),
        ], style={"border": "1px solid #444", "padding": "8px", "margin": "10px 0"}),
        html.Div([
            html.Div([
                html.Label("inspect overlap: A ", style=_LBL),
                dcc.Dropdown(id="ovl-a", value=0,
                             options=[{"label": "tile 0", "value": 0}],
                             style={"display": "inline-block", "width": "160px"}),
                html.Label("  B ", style=_LBL),
                dcc.Dropdown(id="ovl-b", value=1,
                             options=[{"label": "tile 0", "value": 0}],
                             style={"display": "inline-block", "width": "160px"}),
                html.Label("  zoom ", style=_LBL),
                dcc.Dropdown(id="ovl-zoom", value=1,
                             options=[{"label": f"{z}x", "value": z}
                                      for z in (1, 2, 4, 8)],
                             style={"display": "inline-block", "width": "70px"}),
                html.Label("  element ", style=_LBL),
                dcc.Dropdown(id="ovl-line", options=_LINE_OPTIONS,
                             searchable=True, placeholder="same as canvas",
                             style={"display": "inline-block", "width": "200px"}),
                html.Button("Inspect overlap", id="ovl-btn", n_clicks=0,
                            style={"marginLeft": "10px"}),
            ], style={"marginTop": "10px", "alignItems": "center"}),
            html.Div([
                html.Label("ROI (canvas px, optional — blank = full overlap): ",
                           style=_LBL),
                html.Label("x ", style=_LBL),
                dcc.Input(id="ovl-x", type="number", style={"width": "5rem"}),
                html.Label("y ", style=_LBL),
                dcc.Input(id="ovl-y", type="number", style={"width": "5rem"}),
                html.Label("w ", style=_LBL),
                dcc.Input(id="ovl-w", type="number", min=1,
                          style={"width": "5rem"}),
                html.Label("h ", style=_LBL),
                dcc.Input(id="ovl-h", type="number", min=1,
                          style={"width": "5rem"}),
            ], style={"marginTop": "8px", "alignItems": "center"}),
            dcc.Graph(id="ovl-graph", config={"displayModeBar": False},
                      style={"width": "100%", "maxWidth": "980px"}),
            html.Div(id="ovl-status", style={"margin": "8px 0"}),
        ], style={"border": "1px solid #444", "padding": "8px", "margin": "10px 0"}),
            ], open=True),

        # ---------------- stage 5: export ----------------
        html.Details([
            html.Summary("5 · Export", style=_STAGE_HDR),
            html.Div([
            dcc.RadioItems(id="out-fmt", value="ome", style={"display": "inline-block"},
                           labelStyle=_LBL,
                           options=[
                {"label": " ome", "value": "ome"}, {"label": " npz", "value": "npz"},
                {"label": " h5", "value": "h5"}, {"label": " fits", "value": "fits"}]),
            html.Span(" (fits output = float32)", style={"color": "#888", "fontSize": "0.85em"}),
            # writable output dir: server-side path, default = server $PWD
            # (2026-12-01c)
            html.Label("  dir: ", style=_LBL),
            dcc.Input(id="out-dir", type="text", value=str(Path.cwd()),
                      placeholder=str(Path.cwd()),
                      style={"width": "16rem", "display": "inline-block", "marginLeft": "8px",
                             "color": _INPUT_TEXT}),
            # The extension is owned by the code from the chosen format
            # (logic.final_output_path, 2026-12-01): base name only here.
            dcc.Input(id="out-name", type="text", placeholder="mosaic",
                      style={"width": "14rem", "display": "inline-block", "marginLeft": "12px",
                             "color": _INPUT_TEXT}),
            html.Button("Generate mosaic", id="gen-btn", n_clicks=0, disabled=True,
                        style={"marginLeft": "12px"}),
            html.Button("Metadati only (JSON+XML)", id="meta-btn", n_clicks=0,
                        title="scrive <nome>.metadata.json e .xml con file usati, allineamenti "
                              "e calibrazioni: da soli bastano a ricreare il mosaico",
                        style={"marginLeft": "8px"}),
        ], style={"marginTop": "16px"}),
        html.Div(id="export-alert", style={"margin": "8px 0"}),
        html.Div(id="meta-alert", style={"margin": "8px 0"}),
        # persistent download buttons: one for the generated mosaic file,
        # one for the metadata JSON (2026-12-01d). They arm (green) as soon
        # as the matching artifact exists, then link the /download route.
        html.Div([
            html.A(id="dl-file", children="⬇ download generated file", href="",
                   style=_DL_BTN_OFF),
            html.A(id="dl-meta", children="⬇ download metadata (JSON)", href="",
                   style=_DL_BTN_OFF),
        ], style={"marginTop": "12px"}),
            ], open=True),
        ]),
         type="circle", color=_ACCENT),
        ], style={"maxWidth": "1100px", "margin": "0 auto", "padding": "12px",
                  "fontFamily": "system-ui, sans-serif", "color": "#eee"}),
    ], style={"backgroundColor": "#111", "minHeight": "100vh",
              "fontFamily": "system-ui, sans-serif"})

    # ------------------------------------------------------------------ token
    @app.callback(Output("token", "data"), Input("token", "data"))
    def _issue_token(t):
        if t:
            return no_update
        s, _ = store.get_or_create(None)
        return s.id

    def _session(token):
        return store.get_or_create(token)[0]

    # --------------------------------------------------- clear session (RAM)
    @app.callback([Output("fetch-alert", "children"),
                   Output("file-list", "children"),
                   Output("file-check", "options"),
                   Output("file-check", "value"),
                   Output("open-btn", "disabled"),
                   Output("open-alert", "children"),
                   Output("cube-list", "children"),
                   Output("cal-rows", "children"),
                   Output("cal-badge", "children"),
                   Output("align-btn", "disabled"),
                   Output("align-alert", "children"),
                   Output("canvas", "children"),
                   Output("canvas-status", "children"),
                   Output("sel-tile", "options"),
                   Output("sel-tile", "value"),
                   Output("transforms", "data"),
                   Output("selected-tile", "data"),
                   Output("gen-btn", "disabled"),
                   Output("export-alert", "children"),
                   Output("meta-alert", "children"),
                   Output("dl-file", "href"),
                   Output("dl-file", "children"),
                   Output("dl-file", "style"),
                   Output("dl-meta", "href"),
                   Output("dl-meta", "children"),
                   Output("dl-meta", "style")],
                  [Input("clear-mem-btn", "n_clicks")],
                  [State("token", "data")])
    def _clear_mem(n, token):
        if not n:
            return (no_update,) * 26
        logic.clear_session(_session(token))
        return (_alert("Memory freed: cubes, calibrations, transforms and "
                       "credentials removed from RAM.", "good"),
                None, [], [], True,
                None, None,
                [], "—", True,
                None, [], "",
                [], None, {}, None,
                True,
                None, None,
                "", "⬇ download generated file", dict(_DL_BTN_OFF),
                "", "⬇ download metadata (JSON)", dict(_DL_BTN_OFF))

    # ---------------------------------------------------------- stage 1: fetch
    @app.callback([Output("fetch-alert", "children"),
                   Output("file-list", "children"),
                   Output("file-check", "options"),
                   Output("file-check", "value"),
                   Output("open-btn", "disabled")],
                  [Input("token", "data"),
                   Input("fetch-btn", "n_clicks")],
                  [State("local-dir", "value"), State("webdav-url", "value"),
                   State("webdav-user", "value"), State("webdav-pass", "value"),
                   State("allow-http", "value")])
    def _fetch(token, n, local_dir, webdav_url, webdav_user, webdav_pass, allow_http):
        if not n:
            return (no_update,) * 5
        out = logic.fetch_listing(_session(token), local_dir, webdav_url,
                                  webdav_user, webdav_pass, allow_http=bool(allow_http))
        if out["status"] == "error":
            return (_alert(out["error"], "bad"),) + (no_update,) * 3 + (True,)
        names = [e["name"] for e in out["entries"]]
        return _alert(f"Listed {len(names)} supported file(s) — metadata only, nothing downloaded.",
                      "good"), \
            html.Div(f"{len(names)} file(s):"), names, names, False

    # ---------------------------------------------------------- stage 2: open
    @app.callback([Output("open-alert", "children"),
                   Output("cube-list", "children"),
                   Output("cal-rows", "children"),
                   Output("cal-badge", "children"),
                   Output("align-btn", "disabled")],
                  [Input("token", "data"), Input("open-btn", "n_clicks")],
                  [State("file-check", "value"),
                   State("map-cmap", "value"), State("map-log", "value"),
                   State("map-min", "value"), State("map-max", "value")])
    def _open(token, n, selected, map_cmap, map_log, map_min, map_max):
        if not n:
            # Refresh restore (2026-12-01): token trigger with a live
            # session that still has opened cubes -> rebuild the stage 2/3
            # UI from the session (no re-download) instead of going blank.
            s = store.get(token)
            if s is None or not s.cubes:
                return (no_update,) * 5
            vmin = _num(map_min); vmax = _num(map_max)
            if vmin is not None and vmax is not None and vmin > vmax:
                vmin, vmax = vmax, vmin
            rows, cal_rows = [], []
            for i in range(len(s.cubes)):
                st = logic.tile_state(s, i)
                cal_rows.extend(_tile_row(i, st, s.cubes[i], map_cmap or "greys_r",
                                          bool(map_log), vmin, vmax))
                rows.append(html.Div([
                    html.B(f"{i}. {st['name']}"),
                    html.Span(f"  {st['shape'][0]}×{st['shape'][1]}×{st['shape'][2]} · "
                              f"{'calibrated' if st['calibrated'] else 'NOT calibrated'}"
                              + (" · no mask → assumed fully acquired" if not st["has_mask"] else ""),
                              style={"color": "#999"}),
                ]))
            errs = "\n".join(f"- {k}: {v}" for k, v in s.cube_errors.items())
            ok = logic.all_calibrated(s)
            return (_alert(f"Session restored: {len(s.cubes)} cube(s) still open — "
                           f"nothing was re-downloaded."
                           + (f" Skipped:\n{errs}" if errs else ""),
                           "good" if not errs else "warn"),
                    rows, cal_rows,
                    ("All calibrated ✓" if ok else "calibration pending…"), not ok)
        s = _session(token)
        out = logic.open_selected(s, selected or [])
        if out["status"] == "error":
            return (_alert(out["error"], "bad"),) + (no_update,) * 4
        vmin = _num(map_min); vmax = _num(map_max)
        if vmin is not None and vmax is not None and vmin > vmax:
            vmin, vmax = vmax, vmin
        rows, cal_rows = [], []
        for i, info in enumerate(out["loaded"]):
            st = logic.tile_state(s, i)
            cal_rows.extend(_tile_row(i, st, s.cubes[i], map_cmap or "greys_r",
                                      bool(map_log), vmin, vmax))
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
                   Output({"type": "cal-tile-badge", "index": ALL}, "children"),
                   Output({"type": "cal-tile-badge", "index": ALL}, "style"),
                   Output("cal-badge", "children"),
                   Output("align-btn", "disabled")],
                  [Input("token", "data"),
                   Input({"type": "apply-cal", "index": ALL}, "n_clicks"),
                   Input({"type": "spec-ax", "index": ALL}, "value")],
                  [State({"type": "cal-m", "index": ALL}, "value"),
                   State({"type": "cal-q", "index": ALL}, "value"),
                   State({"type": "ref-points", "index": ALL}, "data")])
    def _apply_cal(token, triggers, ax_vals, m_vals, q_vals, points_l):
        # NOTE: parameter order follows the declared inputs (spec-ax is the
        # 3rd input, ref-points the last State). A 2026-12-01d misalignment
        # here made m_vals receive the spec-ax list -> "m/q: Expected a
        # number, got []" and ref-points never reached the fit.
        ctx = callback_context
        trig = ctx.triggered or []
        # apply-cal: click (truthy n_clicks); spec-ax: any change (the value
        # itself — [] or ["adc"] — selects the axis, 2026-12-01d)
        apply_fired = [t for t in trig
                       if "apply-cal" in t["prop_id"] and t["value"]]
        ax_fired = [t for t in trig if "spec-ax" in t["prop_id"]]
        n = len(m_vals)
        if not apply_fired and not ax_fired:
            return [no_update] * n, [no_update] * n, [no_update] * n, \
                   [no_update] * n, no_update, no_update
        s = _session(token)
        statuses, figs = [no_update] * n, [no_update] * n
        badge_txt, badge_style = [no_update] * n, [no_update] * n
        if apply_fired:
            i = _idx_from_prop(apply_fired[0]["prop_id"])
            out = logic.apply_calibration(s, i, m_vals[i], q_vals[i], points_l[i] or [])
            if out["status"] == "error":
                statuses[i] = _alert(out["error"], "bad")
            else:
                extra = (f" · max residual {out['residual']:.3g} keV over {out['n_points']} pts"
                         if out.get("residual") is not None else "")
                statuses[i] = html.Span(
                    f"m={out['m']:.6g}, q={out['q']:.6g} [{out['provenance']}]{extra}")
                figs[i] = _spectrum_figure(s.cubes[i], s.cal[i]["m"], s.cal[i]["q"])
                badge_txt[i] = f"calibrated ({out['provenance']})"
                badge_style[i] = {"color": "#6c6"}
        for t in ax_fired:
            j = _idx_from_prop(t["prop_id"])
            if j is None or j >= len(s.cubes):
                continue
            cal = s.cal.get(j) or {}
            figs[j] = _spectrum_figure(s.cubes[j], cal.get("m"), cal.get("q"),
                                       adc=bool(t.get("value")))
        ok = logic.all_calibrated(s)
        return statuses, figs, badge_txt, badge_style, \
            ("All calibrated ✓" if ok else "calibration pending…"), not ok

    # -------------------------------------- reference points: add/clear/del
    @app.callback([Output({"type": "ref-points", "index": ALL}, "data"),
                   Output({"type": "ref-rows", "index": ALL}, "children")],
                  [Input("token", "data"),
                   Input({"type": "ref-add", "index": ALL}, "n_clicks"),
                   Input({"type": "ref-clear", "index": ALL}, "n_clicks"),
                   Input({"type": "ref-del", "index": ALL, "row": ALL}, "n_clicks")],
                  [State({"type": "ref-points", "index": ALL}, "data"),
                   State({"type": "ref-c-in", "index": ALL}, "value"),
                   State({"type": "ref-e-in", "index": ALL}, "value")])
    def _ref_edit(token, add_trig, clear_trig, del_trig, points_l, c_vals, e_vals):
        ctx = callback_context
        ev = {}
        for t in (ctx.triggered or []):
            for rtype in ("ref-add", "ref-clear", "ref-del"):
                d = _match_id(t["prop_id"], rtype)
                if d:
                    ev[rtype] = d
        n = len(points_l)
        if not ev:
            return [no_update] * n, [no_update] * n
        new_points = [list(p) for p in (points_l or [])]
        touched = set()
        if "ref-del" in ev:
            i, j = ev["ref-del"]["index"], ev["ref-del"]["row"]
            if i < n and j < len(new_points[i]):
                del new_points[i][j]
                touched.add(i)
        if "ref-clear" in ev:
            i = ev["ref-clear"]["index"]
            if i < n:
                new_points[i] = []
                touched.add(i)
        if "ref-add" in ev:
            i = ev["ref-add"]["index"]
            if i < n:
                c_s = str(c_vals[i]).strip() if c_vals[i] is not None else ""
                e_s = str(e_vals[i]).strip()
                try:
                    ch = int(float(c_s))
                except ValueError:
                    ch = None
                if ch is not None and ch >= 0 and ch == float(c_s) and e_s:
                    pair = [ch, e_s]
                    if pair not in new_points[i]:  # no silent duplicates
                        new_points[i].append(pair)
                    touched.add(i)
        return ([no_update if i not in touched else new_points[i] for i in range(n)],
                [no_update if i not in touched else _ref_rows(i, new_points[i])
                 for i in range(n)])

    # --------------------------------------------------- stage 3: map figures
    @app.callback(Output({"type": "cal-map", "index": ALL}, "figure"),
                  [Input("token", "data"), Input("map-cmap", "value"),
                   Input("map-log", "value"), Input("map-min", "value"),
                   Input("map-max", "value")])
    def _paint_maps(token, cmap, logval, vmin, vmax):
        s = store.get(token)
        if s is None or not s.cubes:
            return []
        vmin = _num(vmin); vmax = _num(vmax)
        if vmin is not None and vmax is not None and vmin > vmax:
            vmin, vmax = vmax, vmin
        return [_map_figure(total_map_raw(c.array), cmap or "greys_r",
                            bool(logval), vmin, vmax) for c in s.cubes]

    # -------------------------------------------------------- stage 3 → 4 gate
    @app.callback([Output("align-alert", "children"),
                   Output("align-note", "children"),
                   Output("canvas-status", "children"),
                   Output("sel-tile", "options"),
                   Output("gen-btn", "disabled"),
                   Output("transforms", "data"),
                   Output("opt-anchor", "options"),
                   Output("ovl-a", "options"),
                   Output("ovl-b", "options")],
                  [Input("token", "data"), Input("align-btn", "n_clicks")])
    def _align(token, n):
        if not n:
            # Refresh restore (2026-12-01): rebuild the stage-4 UI from a
            # live session that is already aligned — positions kept, no
            # re-cascade.
            s = store.get(token)
            if s is not None and s.align_ready:
                transforms = {str(i): dict(t) for i, t in s.transforms.items()}
                opts = [{"label": f"tile {i} · {nm}", "value": i}
                        for i, nm in enumerate(s.cube_names)]
                return (_alert(f"Session restored: alignment active — "
                               f"{len(opts)} tile(s), positions kept.", "good"),
                        "Alignment restored — existing positions kept.",
                        "drag to place · arrow keys nudge (Shift = 10 px) · releases snap to integer pixels",
                        opts, False, transforms, opts, opts, opts)
            return (no_update,) * 9
        s = _session(token)
        out = logic.begin_alignment(s)
        if out["status"] == "error":
            return (_alert(out["error"], "bad"),) + (no_update,) * 8
        transforms = {str(i): dict(t) for i, t in s.transforms.items()}
        opts = [{"label": f"tile {i} · {t['name']}", "value": i} for i, t in enumerate(out["tiles"])]
        return _alert(f"Alignment ready — {len(out['tiles'])} tile(s). {out['pitch_note']}",
                      "good"), \
            out["pitch_note"] + " Initial positions are a cascade, not registration.", \
            "drag to place · arrow keys nudge (Shift = 10 px) · releases snap to integer pixels", \
            opts, False, transforms, opts, opts, opts

    # ------------------------------------------------------- stage 4: controls
    @app.callback([Output("transforms", "data"), Output("canvas-status", "children")],
                  [Input("nudge-left", "n_clicks"), Input("nudge-right", "n_clicks"),
                   Input("nudge-up", "n_clicks"), Input("nudge-down", "n_clicks"),
                   Input("rot-cw-btn", "n_clicks"), Input("rot-ccw-btn", "n_clicks"),
                   Input("flipx-btn", "n_clicks"), Input("flipy-btn", "n_clicks"),
                   Input("z-up-btn", "n_clicks"), Input("z-down-btn", "n_clicks"),
                   Input("reset-btn", "n_clicks"),
                   Input("opacity", "value"), Input("visible", "value"),
                   Input("transform-queue-in", "value")],
                  [State("token", "data"), State("sel-tile", "value"),
                   State("transforms", "data")])
    def _ctl(nl, nr, nu, nd, nrotcw, nrotccw, nfx, nfy, nzup, nzdown, nreset,
             opacity, visible, queue, token, selected, transforms):
        ctx = callback_context
        if not ctx.triggered:
            return no_update, no_update
        s = _session(token)
        if not s.align_ready:
            return no_update, no_update
        changed = {t["prop_id"].split(".")[0]: t for t in ctx.triggered}

        # queue (drag/keyboard release) carries positions for every tile moved
        # in one gesture — {p: [[i,x,y],...]} (multi-drag, 2026-12-01c)
        if "transform-queue-in" in changed and queue:
            q = json.loads(queue)
            pos = q.get("p") or [[q["i"], q["x"], q["y"]]]  # legacy shape
            new_transforms = dict(transforms or {})
            last = None
            for entry in pos:
                i = int(entry[0])
                if i not in s.transforms:
                    continue
                out = logic.set_transform(s, i, {"x": int(entry[1]), "y": int(entry[2])})
                if out["status"] == "error":
                    return no_update, _alert(out["error"], "bad")
                new_transforms[str(i)] = out["transform"]
                last = (i, out["transform"])
            if last is None:
                return no_update, no_update
            return new_transforms, _ctl_status(last[0], last[1])

        idxs = _selected_list(selected)
        if not idxs:
            return no_update, no_update
        new_transforms = dict(transforms or {})
        last = None
        for i in idxs:
            cur = s.transforms.get(i)
            if cur is None:
                continue
            if "nudge-left" in changed:
                patch = {"x": cur["x"] - 1}
            elif "nudge-right" in changed:
                patch = {"x": cur["x"] + 1}
            elif "nudge-up" in changed:
                patch = {"y": cur["y"] - 1}
            elif "nudge-down" in changed:
                patch = {"y": cur["y"] + 1}
            elif "rot-cw-btn" in changed:
                patch = {"rot90": (cur["rot90"] + 3) % 4}  # screen-clockwise
            elif "rot-ccw-btn" in changed:
                patch = {"rot90": (cur["rot90"] + 1) % 4}  # screen-counter-clockwise
            elif "flipx-btn" in changed:
                patch = {"flip_x": not cur["flip_x"]}
            elif "flipy-btn" in changed:
                patch = {"flip_y": not cur["flip_y"]}
            elif "z-up-btn" in changed:
                patch = {"z": max(t.get("z", 0) for t in s.transforms.values()) + 1}
            elif "z-down-btn" in changed:
                patch = {"z": min(t.get("z", 0) for t in s.transforms.values()) - 1}
            elif "reset-btn" in changed:
                patch = {"x": i * logic.CASCADE_STEP, "y": i * logic.CASCADE_STEP,
                         "rot90": 0, "flip_x": False, "flip_y": False}
            elif "opacity" in changed:
                patch = {"opacity": float(opacity)}
            elif "visible" in changed:
                patch = {"visible": bool(visible)}
            else:
                return no_update, no_update
            out = logic.set_transform(s, i, patch)
            if out["status"] == "error":
                return no_update, _alert(out["error"], "bad")
            new_transforms[str(i)] = out["transform"]
            last = (i, out["transform"])
        if last is None:
            return no_update, no_update
        return new_transforms, _ctl_status(last[0], last[1])

    # ---------------- stage 4: M3 registration (optimise/apply/undo) ---------
    @app.callback([Output("opt-status", "children"),
                   Output("opt-apply", "disabled")],
                  [Input("opt-btn", "n_clicks"),
                   State("token", "data"), State("sel-tile", "value"),
                   State("opt-scope", "value"), State("opt-anchor", "value"),
                   State("opt-radius", "value")])
    def _optimise(n, token, selected, scope, anchor, radius):
        if not n:
            return no_update, no_update
        out = logic.optimise_placing(_session(token),
                                     scope=scope or "selected",
                                     selected=_selected_list(selected),
                                     anchor=int(anchor) if anchor is not None else 0,
                                     radius=int(radius) if radius is not None else 32)
        if out["status"] == "error":
            return _alert(out["error"], "bad"), True
        lines = [f"Proposal (pure — nothing moved yet): scope={out['scope']}, "
                 f"anchor=tile {out['anchor']}, search ±{out['radius']} px, "
                 f"{out['n_pairs']} pair(s) matched, "
                 f"windows: {', '.join(out['windows']) or 'total'}."]
        for t in out["per_tile"]:
            if t["moved"]:
                extra = (f" · best score {t['best_score']:.3f}"
                         if t["best_score"] is not None else "")
                lines.append(f"  tile {t['i']} {t['name']}: "
                             f"move ({t['dx']:+d}, {t['dy']:+d}){extra}")
            else:
                why = t["reason"] or ("no informative overlap found"
                                      if t["n_pairs"] == 0
                                      else "already at the proposed position")
                lines.append(f"  tile {t['i']} {t['name']}: not moved ({why})")
        for r in out["rejected_edges"]:
            lines.append(f"  rejected edge: {r}")
        if out["disconnected"]:
            lines.append(f"  note: tile(s) {out['disconnected']} not connected "
                         f"to the anchor — left untouched.")
        if out["n_moved"]:
            lines.append("Review, then press Apply proposal.")
            return _alert("\n".join(lines), "good"), False
        return _alert("\n".join(lines) + "\nNothing to apply.", "warn"), True

    @app.callback([Output("transforms", "data"),
                   Output("opt-status", "children"),
                   Output("opt-apply", "disabled")],
                  [Input("opt-apply", "n_clicks"), State("token", "data")])
    def _apply_optimise(n, token):
        if not n:
            return no_update, no_update, no_update
        s = _session(token)
        out = logic.apply_proposal(s)
        if out["status"] == "error":
            return no_update, _alert(out["error"], "bad"), True
        if not out["moved"]:
            return no_update, _alert(out["note"], "warn"), True
        transforms = {str(i): dict(t) for i, t in s.transforms.items()}
        moved = ", ".join(f"tile {i} ({dx:+d},{dy:+d})"
                          for i, dx, dy in out["moved"])
        return transforms, \
            _alert(f"Applied — {moved}. Undo is available until you place a "
                   "tile by hand.", "good"), \
            True

    @app.callback([Output("transforms", "data"),
                   Output("opt-status", "children")],
                  [Input("undo-btn", "n_clicks"), State("token", "data")])
    def _undo(n, token):
        if not n:
            return no_update, no_update
        s = _session(token)
        out = logic.undo_placing(s)
        if out["status"] == "error":
            return no_update, _alert(out["error"], "bad")
        transforms = {str(i): dict(t) for i, t in s.transforms.items()}
        return transforms, _alert(
            "Reverted the last applied Optimise placing.", "good")

    # the Undo button mirrors the session snapshot on every transforms change
    # (drag/nudge commit, Apply, Undo, refresh restore)
    @app.callback(Output("undo-btn", "disabled"),
                  [Input("token", "data"), Input("transforms", "data")])
    def _undo_state(token, _transforms):
        s = store.get(token)
        return True if s is None else s.undo_snapshot is None

    # ---------------- stage 4: M3 inspect overlap (native-resolution ROI) ----
    @app.callback([Output("ovl-graph", "figure"),
                   Output("ovl-status", "children")],
                  [Input("ovl-btn", "n_clicks"),
                   State("token", "data"), State("ovl-a", "value"),
                   State("ovl-b", "value"), State("ovl-zoom", "value"),
                   State("ovl-x", "value"), State("ovl-y", "value"),
                   State("ovl-w", "value"), State("ovl-h", "value"),
                   State("ovl-line", "value")])
    def _inspect_overlap(n, token, a, b, zoom, x, y, w, h, line):
        if not n:
            return no_update, no_update
        s = _session(token)
        roi = None
        if any(v is not None for v in (x, y, w, h)):
            if any(v is None for v in (x, y, w, h)):
                return no_update, _alert(
                    "The ROI must be either fully empty or four values "
                    "(x, y, w, h).", "bad")
            roi = [x, y, w, h]
        win = None
        if line:
            kev = _LINE_VALUES.get(line)
            if kev is None:
                return no_update, _alert(f"Unknown line: {line}.", "bad")
            win = (line, kev, 0.02)
        out = logic.inspect_overlap(s, a, b, zoom=zoom or 1, roi=roi,
                                    window=win)
        if out["status"] == "error":
            return no_update, _alert(out["error"], "bad")
        eff = win if win is not None else s.window
        if eff is None:
            win_desc = "total counts"
        else:
            name, e, wkev = eff
            win_desc = f"window {name} ({e:.3g} keV ±{wkev / 2:.3g})"
        return (_overlap_figure(out["map_a"], out["map_b"], out["a_name"],
                                out["b_name"], out["roi"], out["full_overlap"],
                                out["zoom"], win_desc),
                _alert(out["summary"], "good"))

    # M3: synchronized box zoom — box-zooming either heatmap zooms both to
    # the same region (both crops share the same canvas coordinate system).
    @app.callback(Output("ovl-graph", "figure"),
                  Input("ovl-graph", "relayoutData"),
                  State("ovl-graph", "figure"))
    def _ovl_zoom_sync(relayout, figure):
        """Box-zoom (any row) -> same region on all rows; double-click ->
        full reset on all rows.  dblclick payloads carry only
        '<ax>.autorange: true' (no range keys), and a stale autorange
        flag silently beats a new range, so both attrs are normalized
        per axis on every update (2026-12-03)."""
        if not relayout or figure is None:
            return no_update
        xax = ("xaxis", "xaxis2", "xaxis3")
        yax = ("yaxis", "yaxis2", "yaxis3")
        xr = yr = None
        for ax in xax:
            if f"{ax}.range[0]" in relayout and f"{ax}.range[1]" in relayout:
                xr = [relayout[f"{ax}.range[0]"], relayout[f"{ax}.range[1]"]]
                break
        for ax in yax:
            if f"{ax}.range[0]" in relayout and f"{ax}.range[1]" in relayout:
                yr = [relayout[f"{ax}.range[0]"], relayout[f"{ax}.range[1]"]]
                break
        reset = any(relayout.get(f"{a}.autorange") is True for a in xax + yax)
        if xr is None and yr is None and not reset:
            return no_update
        fig = go.Figure(figure)
        for ax in xax:
            if xr is not None:
                fig.update_layout(**{ax: {"autorange": False, "range": xr}})
            elif reset:
                fig.update_layout(**{ax: {"autorange": True}})
        for ax in yax:
            if yr is not None:
                fig.update_layout(**{ax: {"autorange": False, "range": yr}})
            elif reset:
                fig.update_layout(**{ax: {"autorange": True}})
        return fig

    # ---------------- stage 4: line picker (dropdown search -> keV) -----------
    @app.callback(Output("win-center", "value"), Input("line-dl", "value"))
    def _line_to_kev(line):
        if line is None:
            return no_update  # clearing the picker must not wipe a free keV
        v = _LINE_VALUES.get(line)
        return None if v is None else f"{v:.10g}"

    # ---------------- stage 3: line picker for reference points (per tile) ----
    # (the separate "search element" field + its filter callback were removed
    # 2026-12-01: the dropdown's built-in menu search already filters lines)
    @app.callback(Output({"type": "ref-e-in", "index": ALL}, "value"),
                  Input({"type": "ref-line-dl", "index": ALL}, "value"))
    def _ref_line_to_kev(lines):
        ctx = callback_context
        idx = None
        for t in (ctx.triggered or []):
            d = _match_id(t["prop_id"], "ref-line-dl")
            if d:
                idx = d["index"]
        out = [no_update] * len(lines)
        if idx is not None:
            v = _LINE_VALUES.get(lines[idx])  # None = picker cleared -> no wipe
            if v is not None:
                out[idx] = f"{v:.10g}"
        return out

    # ---------------- stage 4: click a tile image -> (multi)select it --------
    # JS sends "sel:i:nonce" (plain click -> single selection) or
    # "tgl:i:nonce" (ctrl/shift+click -> toggle, 2026-12-01).
    @app.callback(Output("sel-tile", "value"),
                  [Input("select-queue-in", "value"), State("sel-tile", "value")])
    def _select_queue(v, current):
        parts = (v or "").split(":")
        if len(parts) < 2 or not parts[1].strip().isdigit():
            return no_update
        i = int(parts[1].strip())
        cur = _selected_list(current)
        if parts[0].strip() not in ("sel", "tgl"):
            return no_update  # stale/foreign queue payload
        if parts[0].strip() == "tgl":
            return [x for x in cur if x != i] + ([] if i in cur else [i])
        return [i]

    # -------------------------------------------- stage 4: window + canvas paint
    @app.callback(Output("window-ver", "data"),
                  [Input("token", "data"), Input("line-dl", "value"),
                   Input("win-center", "value"), Input("win-width", "value")])
    def _window(token, line, center, width):
        s = _session(token)
        # the free keV field wins; picking an element just fills it
        e = _num(center)
        if e is None:
            e = _LINE_VALUES.get(line)
        line_name = line if line else ("custom" if e is not None else None)
        w = _num(width) or 0.02
        out = logic.set_window(s, line_name, e, w if e is not None else None)
        if out["status"] == "error":
            return no_update
        return s.window_ver

    @app.callback([Output("canvas", "children"),
                   Output("canvas", "data-selected")],
                  [Input("token", "data"), Input("transforms", "data"),
                   Input("zoom", "value"), Input("window-ver", "data"),
                   Input("sel-tile", "value"), Input("canvas-cmap", "value")])
    def _paint(token, transforms, zoom, ver, selected, cmap):
        s = _session(token)
        if not s.align_ready:
            return no_update, no_update
        # data-selected: comma-joined indices (multi-select, 2026-12-01)
        sel = _selected_list(selected)
        sel_str = ",".join(str(i) for i in sel) if sel else None
        return _canvas_children(s, token, transforms or {}, float(zoom), selected,
                                int(ver or 0), cmap or "greys_r"), sel_str

    # ------------------------------------------------------------------ export
    # The extension is owned by the code from the chosen format
    # (logic.final_output_path, 2026-12-01): the user types a base name only.
    @app.callback([Output("meta-alert", "children"),
                   Output("dl-meta", "href"),
                   Output("dl-meta", "children"),
                   Output("dl-meta", "style")],
                  [Input("token", "data"), Input("meta-btn", "n_clicks")],
                  [State("out-name", "value"), State("out-dir", "value")])
    def _export_meta(token, n, name, out_dir):
        if not n:
            # Page load: re-arm the persistent button from server state
            # (2026-12-01g): the export may have completed even though the
            # UI update was lost or the page was reloaded — the file is
            # still on disk; the server record is the source of truth.
            s = store.get(token)
            if s is not None and s.last_meta:
                mname, mpath = s.last_meta
                if Path(mpath).is_file():
                    return (no_update, f"/download/{token}/{mname}",
                            f"⬇ download {mname}", dict(_DL_BTN))
            return (no_update,) * 4
        s = _session(token)
        stem = (name or "").strip()
        d = (out_dir or "").strip()
        if d and stem:
            stem = str(Path(d) / stem)  # same dir as the mosaic file
        out = logic.export_metadata(s, stem)
        if out["status"] == "error":
            return (_alert(out["error"], "bad"),) + (no_update,) * 3
        # the JSON is the download artifact; the XML stays on disk (both
        # paths are listed in the alert). Absolute: send_file resolves
        # relative paths against the app root, not the CWD.
        jp = Path(out["paths"][0]).resolve()
        s.last_meta = (jp.name, str(jp))
        return (_alert("wrote " + " and ".join(out["paths"])
                       + f" ({out['bytes'][0] // 1024} KiB + {out['bytes'][1] // 1024} KiB)",
                       "good"),
                f"/download/{token}/{Path(jp).name}",
                f"⬇ download {Path(jp).name}", dict(_DL_BTN))

    @app.callback([Output("export-alert", "children"),
                   Output("dl-file", "href"),
                   Output("dl-file", "children"),
                   Output("dl-file", "style")],
                  [Input("token", "data"), Input("gen-btn", "n_clicks")],
                  [State("out-fmt", "value"), State("out-name", "value"),
                   State("out-dir", "value")])
    def _generate(token, n, fmt, name, out_dir):
        if not n:
            # Page load: re-arm the persistent button from server state
            # (2026-12-01g): a mosaic may have been generated even though
            # the UI update was lost or the page was reloaded — the file
            # is still on disk; the server record is the source of truth.
            s = store.get(token)
            if s is not None and s.last_output:
                fname, fpath = s.last_output
                if Path(fpath).is_file():
                    return (no_update, f"/download/{token}/{fname}",
                            f"⬇ download {fname}", dict(_DL_BTN))
            return (no_update,) * 4
        s = _session(token)
        try:
            p = logic.final_output_path((name or "").strip() or "mosaic", fmt,
                                        (out_dir or "").strip())
        except ValueError as e:
            return (_alert(str(e), "bad"),) + (no_update,) * 3
        out = logic.generate_mosaic(s, fmt, p)
        if out["status"] == "error":
            return (_alert(out["error"], "bad"),) + (no_update,) * 3
        s.last_output = (Path(p).name, str(Path(p).resolve()))  # /download route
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
        ok_all = all(v[k] for k in ("counts_exact", "energy_ok", "mask_ok",
                                    "total_counts_ok"))
        fname = Path(p).name
        # persistent bottom button arms (2026-12-01d); disk write unchanged
        return (_alert("\n".join(lines), "good" if ok_all else "warn"),
                f"/download/{token}/{fname}", f"⬇ download {fname}", dict(_DL_BTN))

    # ---------------------------------------------------------- preview routes
    # (Stage-3 tile maps are plotly Graphs, not PNG routes; the /tiles route
    # below still serves the alignment canvas.)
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
            try:
                if cube.energy is not None:
                    img = line_map(counts, e - w / 2, e + w / 2,
                                   energy=cube.energy)
                else:
                    img = line_map(counts, e - w / 2, e + w / 2,
                                   m=s.cal[i]["m"], q=s.cal[i]["q"])
            except ValueError:
                # window outside the cube's energy range -> blank preview
                # (no signal there); do not 500 and break the canvas
                img = np.zeros_like(total_map(counts))
        else:
            img = total_map(counts)
        cmap = request.args.get("cmap") or "greys_r"
        if cmap != "greys_r":
            try:
                img = cmap_lut(cmap)[img]  # u8 0..255 -> RGB LUT
            except ValueError:
                pass  # unknown name: stay grey (never 500)
        return Response(write_png(img), content_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.server.route("/download/<token>/<path:fname>")
    def _download(token, fname):
        s = store.get(token)
        if s is None:
            return Response("not found", status=404)
        # serve only the exact file just generated / exported (no traversal)
        for saved in (s.last_output, s.last_meta):
            if not saved:
                continue
            saved_name, saved_path = saved
            if Path(fname).name == saved_name and Path(saved_path).is_file():
                return send_file(saved_path)
        return Response("not found", status=404)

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
    // Commit a tile position. The Dash 4.5 renderer ignores synthetic
        // dispatchEvent('input') (isTrusted path), so call the input's React
        // onChange directly — the same handler real typing goes through.
        function setPropValue(id, val) {
            var el = document.getElementById(id);
            if (!el) return;
            var key = Object.keys(el).find(function (k) {
                return k.indexOf('__reactProps$') === 0;
            });
            if (key && el[key] && el[key].onChange) {
                el.value = val;
                el[key].onChange({target: el});
                return;
            }
            el.value = val;  // fallback for older Dash builds
            el.dispatchEvent(new Event('input', {bubbles:true}));
        }
        function queueAll(pos) {  // pos = [[i,x,y], ...] (multi-drag, 2026-12-01c)
            setPropValue('transform-queue-in',
                         JSON.stringify({p: pos, n: Date.now()}));
        }
        // keep a tile at least 1 px inside the canvas's current extent so it
        // can never be dragged off the background (2026-12-01c); the extent
        // grows with the other tiles, so it stays reachable
        function clampPos(cv, it, nx, ny) {
            var cw = Math.max(cv.clientWidth, cv.scrollWidth) / it.zoom;
            var ch = Math.max(cv.clientHeight, cv.scrollHeight) / it.zoom;
            return [Math.min(Math.max(nx, -it.w + 1), cw - 1),
                    Math.min(Math.max(ny, -it.h + 1), ch - 1)];
        }
    canvas.addEventListener('pointerdown', function (ev) {
      var img = ev.target.closest ? ev.target.closest('img[data-i]') : null;
      if (!img) return;
      ev.preventDefault();
      // if the grabbed tile is part of a multi-selection, drag the whole
      // selection (2026-12-01c); otherwise drag just this tile
      var sel = (canvas.dataset.selected || '').split(',').filter(Boolean).map(Number);
      var grp = (sel.length >= 2 && sel.indexOf(+img.dataset.i) >= 0) ? sel : [+img.dataset.i];
      var items = [];
      grp.forEach(function (gi) {
        var g = canvas.querySelector('img[data-i="' + gi + '"]');
        if (g) items.push({img: g, i: gi, x: +g.dataset.x, y: +g.dataset.y,
                           zoom: zoomOf(g), w: +g.dataset.w, h: +g.dataset.h});
      });
      if (!items.length) return;
      drag = {items: items, sx: ev.clientX, sy: ev.clientY, moved: false};
    });
    canvas.addEventListener('pointermove', function (ev) {
      if (!drag) return;
      if (Math.abs(ev.clientX - drag.sx) + Math.abs(ev.clientY - drag.sy) > 5) {
        drag.moved = true;
      }
      var dx = ev.clientX - drag.sx, dy = ev.clientY - drag.sy;
      drag.items.forEach(function (it) {
        var p = clampPos(canvas, it, it.x + dx / it.zoom, it.y + dy / it.zoom);
        it.img.style.left = (p[0] * it.zoom) + 'px';
        it.img.style.top = (p[1] * it.zoom) + 'px';
      });
    });
    canvas.addEventListener('pointerup', function (ev) {
      if (!drag) return;
      var moved = drag.moved, items = drag.items;
      drag = null;
      if (moved) {
        var pos = [];
        items.forEach(function (it) {
          var p = clampPos(canvas, it,
                           Math.round(parseFloat(it.img.style.left) / it.zoom),
                           Math.round(parseFloat(it.img.style.top) / it.zoom));
          var nx = p[0], ny = p[1];
          it.img.dataset.x = nx; it.img.dataset.y = ny;
          it.img.style.left = (nx * it.zoom) + 'px';
          it.img.style.top = (ny * it.zoom) + 'px';
          pos.push([it.i, nx, ny]);
        });
        queueAll(pos);
      } else {
        // a plain click (no movement) selects the tile; ctrl/shift+click
        // toggles it in the multi-selection (2026-12-01)
        var i = items[0].i;
        var act = (ev.ctrlKey || ev.metaKey || ev.shiftKey) ? 'tgl' : 'sel';
        setPropValue('select-queue-in', act + ':' + i + ':' + Date.now());
      }
    });
    canvas.addEventListener('keydown', function (ev) {
      var raw = canvas.dataset.selected;
      if (raw === undefined || raw === null || raw === '' ||
          raw === 'null' || raw === 'None') return;
      var sel = raw.split(',').filter(Boolean);
      var step = ev.shiftKey ? 10 : 1;
      var dx = 0, dy = 0;
      if (ev.key === 'ArrowLeft') dx = -step;
      else if (ev.key === 'ArrowRight') dx = step;
      else if (ev.key === 'ArrowUp') dy = -step;
      else if (ev.key === 'ArrowDown') dy = step;
      else return;
      ev.preventDefault();
      // nudge every selected tile in ONE commit (multi-select, 2026-12-01),
      // positions clamped to the canvas extent (2026-12-01c)
      var pos = [];
      sel.forEach(function (si) {
        var img = canvas.querySelector('img[data-i="' + si + '"]');
        if (!img) return;
        var zoom = zoomOf(img);
        var p = clampPos(canvas, {zoom: zoom, w: +img.dataset.w, h: +img.dataset.h},
                         +img.dataset.x + dx, +img.dataset.y + dy);
        var nx = p[0], ny = p[1];
        img.dataset.x = nx; img.dataset.y = ny;
        img.style.left = (nx * zoom) + 'px';
        img.style.top = (ny * zoom) + 'px';
        pos.push([+img.dataset.i, nx, ny]);
      });
      if (pos.length) queueAll(pos);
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