"""Scaffold test for the M4 Dash app (five collapsible stages as native
<details>, open by default; stage-driven layout).

These tests pin the invariants that matter for the rest of the codebase.
"""
import numpy as np
import pytest

pytest.importorskip("dash")

from xrf_mosaic.ui import build_app
from xrf_mosaic.ui import logic
from xrf_mosaic.ui.session import Session


def _all_ids(node, acc=None):
    """Collect every string ``id`` from a Dash layout (component tree or
    plotly-json dict tree)."""
    if acc is None:
        acc = set()
    if node is None:
        return acc
    if isinstance(node, dict):
        props = node.get("props") or {}
        if isinstance(props.get("id"), str):
            acc.add(props["id"])
        _all_ids(props.get("children"), acc)
    elif isinstance(node, (list, tuple)):
        for c in node:
            _all_ids(c, acc)
    elif hasattr(node, "_prop_names"):  # Dash component instance
        nid = getattr(node, "id", None)
        if isinstance(nid, str):
            acc.add(nid)
        _all_ids(getattr(node, "children", None), acc)
    return acc


def _layout_ids():
    return _all_ids(build_app().layout)


def test_build_app_returns_dash_app():
    app = build_app()
    assert app is not None
    assert app.layout is not None


def test_layout_has_the_four_stage_entry_points():
    ids = _layout_ids()
    # One primary action per stage: data access, open, calibration->align, export
    for stage_id in ("fetch-btn", "open-btn", "align-btn", "gen-btn"):
        assert stage_id in ids, f"missing stage entry point {stage_id}"
    # Key stage surfaces
    for surface_id in ("local-dir", "cal-badge", "canvas", "line-dl",
                       "out-fmt", "out-name", "export-alert"):
        assert surface_id in ids, f"missing surface {surface_id}"


def test_callbacks_registered_without_duplicate_outputs():
    app = build_app()
    cmap = app.callback_map
    assert len(cmap) >= 11, "expected the full stage callback set to be registered"
    seen = {}
    for key, cb in cmap.items():
        outputs = cb.get("outputs") or []
        if isinstance(outputs, dict):
            outputs = [outputs]
        for out in outputs:
            ident = (out.get("id"), out.get("property"))
            assert ident not in seen, f"duplicate output {ident} (also in {seen[ident]})"
            seen[ident] = key


def test_stage3_map_controls_present():
    ids = _layout_ids()
    for cid in ("map-cmap", "map-min", "map-max"):
        assert cid in ids, f"missing map display control {cid}"


def test_sections_are_open_by_default_details():
    """Each stage section is a native <details> (collapsible from the UI
    with no Bootstrap CSS/JS — it must work in the Jupyter iframe), all
    open by default so first paint is unchanged."""
    from dash import html
    # walk the component-instance tree (Dash 4.5 to_plotly_json() stringifies
    # children, so it cannot be walked as a dict tree)
    items, titles = [], []
    stack = [build_app().layout]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if isinstance(n, html.Details):
            items.append(n)
            ch = n.children
            if ch and isinstance(ch, (list, tuple)) and isinstance(ch[0], html.Summary):
                titles.append(ch[0].children)
        ch = getattr(n, "children", None)
        if ch is None:
            continue
        if isinstance(ch, (list, tuple)):
            stack.extend(ch)
        else:
            stack.append(ch)
    assert len(items) == 5, f"expected 5 collapsible sections, found {len(items)}"
    assert all(it.open for it in items), "sections must start open"
    assert set(titles) == {"1 · Data access", "2 · Open selected data",
                           "3 · Calibration", "4 · Alignment", "5 · Export"}, titles


def _raw_callback(app, key):
    """The raw function behind a registered Dash callback (unwrapped)."""
    cb = app.callback_map[key]["callback"]
    return getattr(cb, "__wrapped__", cb)


def test_line_picker_search_and_free_kev_inputs_present():
    ids = _layout_ids()
    # the separate "search element" field was removed (2026-12-01c): the
    # dropdown's built-in menu search does the filtering
    for cid in ("line-dl", "win-center", "win-width"):
        assert cid in ids, f"missing line picker control {cid}"
    assert "line-search" not in ids  # redundant field removed 2026-12-01c


def test_clear_mem_and_download_buttons_present():
    """clear-memory button + persistent file/metadata download buttons
    (2026-12-01d)."""
    ids = _layout_ids()
    for cid in ("clear-mem-btn", "dl-file", "dl-meta"):
        assert cid in ids, f"missing control {cid}"
    app = build_app()
    key = next(k for k, v in app.callback_map.items()
               if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
               == "_clear_mem")
    # the clear callback must reset canvas, rows AND the export download buttons
    for cid in ("dl-file", "dl-meta", "canvas", "cal-rows"):
        assert cid in key, key


def test_line_dropdown_is_searchable():
    app = build_app()
    found = {}
    stack = [app.layout]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if getattr(n, "id", None) == "line-dl":
            found["searchable"] = n.searchable
            found["options"] = n.options
        ch = getattr(n, "children", None)
        if isinstance(ch, (list, tuple)):
            stack.extend(ch)
        elif ch is not None:
            stack.append(ch)
    assert found.get("searchable") is True, "line-dl must use built-in menu search"
    assert len(found.get("options") or []) > 300, "XRFlines should list hundreds"
    assert any(o["value"] == "Pb (La)" for o in found["options"])


def test_line_to_kev_callback():
    app = build_app()
    from dash import no_update
    cb = _raw_callback(app, "win-center.value")
    assert cb(None) is no_update  # clearing the picker keeps a free keV
    v = cb("Pb (La)")
    assert v is not None and float(v) == pytest.approx(10.551)


def test_num_parsing():
    from xrf_mosaic.ui import app as ui_app
    assert ui_app._num(None) is None
    assert ui_app._num("") is None
    assert ui_app._num("2.5") == 2.5
    assert ui_app._num(float("nan")) is None


def test_map_figure_log_and_bounds():
    import numpy as np
    from xrf_mosaic.ui import app as ui_app
    z = np.array([[0.0, 1.0], [9.0, 100.0]])
    fig = ui_app._map_figure(z, "greys_r", logb=True, vmin=1.0, vmax=9.0)
    tr = fig.data[0]
    # user-requested grey direction: white max / black min (plotly greys_r)
    assert tr.colorscale[0] == (0.0, "rgb(0,0,0)")
    assert tr.colorscale[-1] == (1.0, "rgb(255,255,255)")
    np.testing.assert_allclose(tr.z, np.log10(z + 1.0))
    np.testing.assert_allclose(tr.zmin, np.log10(2.0))
    np.testing.assert_allclose(tr.zmax, np.log10(10.0))
    assert tr.colorbar["title"]["text"] == "log10(counts+1)"


def test_map_figure_swapped_bounds_linear():
    import numpy as np
    from xrf_mosaic.ui import app as ui_app
    z = np.array([[1.0, 2.0]])
    fig = ui_app._map_figure(z, "Jet", logb=False, vmin=2.0, vmax=1.0)
    tr = fig.data[0]
    assert tr.colorscale[0] == (0.0, "rgb(0,0,131)")  # jet starts at dark blue
    assert tr.zmin == 1.0 and tr.zmax == 2.0  # auto-swapped
    assert tr.colorbar["title"]["text"] == "counts"


def test_match_id_pattern_parsing():
    from xrf_mosaic.ui import app as ui_app
    assert ui_app._match_id("ref-add-3.n_clicks", "ref-add") == {"index": 3}
    assert ui_app._match_id("ref-del-2-1.n_clicks", "ref-del") == {"index": 2, "row": 1}
    assert ui_app._match_id("ref-add-3.n_clicks", "ref-clear") is None
    assert ui_app._match_id("transform-queue-in.value", "ref-add") is None
    # Dash 2.x serializes pattern ids as JSON in prop_id
    assert ui_app._match_id('{"index":0,"type":"ref-add"}.n_clicks', "ref-add") == {"index": 0}
    assert ui_app._match_id('{"index":2,"type":"ref-del","row":1}.n_clicks', "ref-del") == {"index": 2, "row": 1}
    assert ui_app._match_id('{"index":0,"type":"ref-clear"}.n_clicks', "ref-add") is None
    assert ui_app._match_id('{"index":"0","type":"ref-add"}.n_clicks', "ref-add") is None
    assert ui_app._match_id("{not json}.n_clicks", "ref-add") is None


def test_ref_rows_render_chips():
    from xrf_mosaic.ui import app as ui_app
    rows = ui_app._ref_rows(0, [[10, "2.307"], [40, "4.510"]])
    html = str(rows)
    assert "10 → 2.307 keV" in html and "40 → 4.510 keV" in html
    del_btn = rows[1].to_plotly_json()["props"]["children"][1].to_plotly_json()["props"]
    assert del_btn["id"] == {"type": "ref-del", "index": 0, "row": 1}
    assert "no points yet" in str(ui_app._ref_rows(0, []))


# ---------------- stage-3 line picker + click-select + colormap -------------

def _pat_ids(node, acc=None):
    """Collect (type, index) pattern ids from a Dash component tree."""
    if acc is None:
        acc = set()
    if isinstance(node, (list, tuple)):
        for c in node:
            _pat_ids(c, acc)
    elif node is not None and hasattr(node, "_prop_names"):
        nid = getattr(node, "id", None)
        if isinstance(nid, dict):
            acc.add((nid.get("type"), nid.get("index")))
        _pat_ids(getattr(node, "children", None), acc)
    return acc


def test_tile_row_has_line_picker():
    import numpy as np
    from types import SimpleNamespace
    from xrf_mosaic.ui import app as ui_app
    cube = SimpleNamespace(array=np.zeros((4, 6, 3), dtype=np.int32))
    info = {"calibrated": False, "has_mask": True, "grid_warning": None,
            "name": "t0", "shape": (4, 6, 3), "m": None, "q": None}
    pats = _pat_ids(ui_app._tile_row(0, info, cube))
    assert ("ref-line-dl", 0) in pats
    assert ("ref-search", 0) not in pats  # redundant field removed 2026-12-01
    assert ("cal-tile-badge", 0) in pats  # row badge updated on Apply (2026-12-01c)


def _cb_key(app, suffix):
    for key in app.callback_map:
        if key.endswith(suffix):
            return key
    raise KeyError(suffix)


def test_ref_line_to_kev_callback():
    from types import SimpleNamespace
    from dash import no_update
    from xrf_mosaic.ui import app as ui_app
    app = build_app()
    cb = _raw_callback(app, _cb_key(app, '"type":"ref-e-in"}.value'))
    orig = ui_app.callback_context
    try:
        ui_app.callback_context = SimpleNamespace(triggered=[])
        assert cb([None, None]) == [no_update, no_update]
        ui_app.callback_context = SimpleNamespace(
            triggered=[{"prop_id": '{"index":1,"type":"ref-line-dl"}.value'}])
        out = cb([None, "Pb (La)"])
        assert out[0] is no_update
        assert out[1] == "10.551"
    finally:
        ui_app.callback_context = orig


def test_select_queue_callback():
    from dash import no_update
    app = build_app()
    cb = _raw_callback(app, "sel-tile.value")
    # "sel:i:nonce" = plain click (single select); "tgl:i:nonce" =
    # ctrl/shift+click (toggle in the multi-selection, 2026-12-01)
    assert cb("sel:3:1234567", None) == [3]
    assert cb("tgl:4:1", [0, 2]) == [0, 2, 4]
    assert cb("tgl:2:1", [0, 2]) == [0]
    assert cb("", None) is no_update
    assert cb("sel:x:1", None) is no_update
    assert cb("3:1", None) is no_update  # old protocol no longer accepted


def test_favicon_in_index():
    assert "data:image/png;base64" in build_app().index_string


def test_canvas_cmap_in_layout_and_src():
    import numpy as np
    from types import SimpleNamespace
    from xrf_mosaic.ui import app as ui_app
    assert "canvas-cmap" in _layout_ids()

    counts = np.zeros((4, 6, 3), dtype=np.int32)
    s = SimpleNamespace(align_ready=True, window=None,
                        tiles=[SimpleNamespace(counts=counts)],
                        transforms={0: {"rot90": 1, "flip_x": False, "flip_y": False,
                                        "x": 2, "y": 3, "opacity": 1.0,
                                        "visible": True}})
    out = ui_app._canvas_children(s, "tok", {}, 1.0, None, 7, cmap="Jet")
    img = out[0]
    assert "&cmap=Jet" in img.src
    assert img.src.endswith("&t=100")  # rot90=1, flipx=0, flipy=0
    # rot90 swaps the pixel dims: original 4x6 -> box must be 6 tall x 4 wide
    assert img.style["width"] == 4 and img.style["height"] == 6
    assert out[0].src != ui_app._canvas_children(
        s, "tok", {}, 1.0, None, 7, cmap="greys_r")[0].src

# ---------------- stage-4 multi-select, rotation icons, z-order (2026-12-01) ----

def test_selected_list_normalization():
    from xrf_mosaic.ui import app as ui_app
    sl = ui_app._selected_list
    assert sl(None) == []
    assert sl(3) == [3]
    assert sl([0, "2", None, "x"]) == [0, 2]
    assert sl([0, 2, 0]) == [0, 2, 0]  # no dedup: order is the user's choice


def test_stage4_multi_select_controls_present():
    ids = _layout_ids()
    for cid in ("rot-cw-btn", "rot-ccw-btn", "z-up-btn", "z-down-btn"):
        assert cid in ids, f"missing stage-4 control {cid}"
    assert "rot-btn" not in ids  # replaced by the arrow-icon buttons


def test_sel_tile_dropdown_is_multi():
    found = {}
    stack = [build_app().layout]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if getattr(n, "id", None) == "sel-tile":
            found["multi"] = n.multi
        ch = getattr(n, "children", None)
        if isinstance(ch, (list, tuple)):
            stack.extend(ch)
        elif ch is not None:
            stack.append(ch)
    assert found.get("multi") is True, "sel-tile dropdown must be multi=True"


def test_canvas_children_multi_select_outline_and_zindex():
    import numpy as np
    from types import SimpleNamespace
    from xrf_mosaic.ui import app as ui_app
    counts = np.zeros((4, 6, 3), dtype=np.int32)

    def tr(**kw):
        return {**{"rot90": 0, "flip_x": False, "flip_y": False, "x": 0,
                   "y": 0, "opacity": 1.0, "visible": True, "z": 0}, **kw}

    s = SimpleNamespace(align_ready=True, window=None,
                        tiles=[SimpleNamespace(counts=counts),
                               SimpleNamespace(counts=counts)],
                        transforms={0: tr(x=1, y=2, z=5), 1: tr(x=3, y=4, z=-1)})
    out = ui_app._canvas_children(s, "tok", {}, 1.0, [0, 1], 7)
    assert out[0].style["outline"] != "none"
    assert out[1].style["outline"] != "none"
    assert out[0].style["zIndex"] == 5 and out[1].style["zIndex"] == -1
    out2 = ui_app._canvas_children(s, "tok", {}, 1.0, 1, 7)  # legacy single int
    assert out2[0].style["outline"] == "none"
    assert out2[1].style["outline"] != "none"
    out3 = ui_app._canvas_children(s, "tok", {}, 1.0, None, 7)
    assert out3[0].style["outline"] == "none"
    assert out3[1].style["outline"] == "none"


def test_paint_data_selected_comma_joined():
    import time
    from types import SimpleNamespace
    from xrf_mosaic.ui import app as ui_app
    app = build_app()
    s = SimpleNamespace(align_ready=True, window=None, tiles=[], transforms={},
                        last_seen=time.time(), touch=lambda: None)
    ui_app.store._sessions["tok-mstest"] = s
    try:
        key = next(k for k, v in app.callback_map.items()
                   if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
                   == "_paint")
        cb = _raw_callback(app, key)
        _, sel = cb("tok-mstest", {}, 1.0, 1, [0, 2], "greys_r")
        assert sel == "0,2"
        _, sel = cb("tok-mstest", {}, 1.0, 1, 1, "greys_r")
        assert sel == "1"
        _, sel = cb("tok-mstest", {}, 1.0, 1, None, "greys_r")
        assert sel is None
    finally:
        ui_app.store._sessions.pop("tok-mstest", None)


def test_ctl_multi_select_applies_to_all_selected(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import app as ui_app
    s = tgm.setup_session(tmp_path)
    ui_app.store._sessions[s.id] = s
    app = build_app()
    key = next(k for k, v in app.callback_map.items()
               if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
               == "_ctl")
    cb = _raw_callback(app, key)

    def with_ctx(prop_id):
        monkeypatch.setattr(
            ui_app, "callback_context",
            SimpleNamespace(triggered=[{"prop_id": prop_id, "value": 1}]))

    transforms = {str(i): dict(t) for i, t in s.transforms.items()}
    x0, x1 = s.transforms[0]["x"], s.transforms[1]["x"]
    with_ctx("nudge-right.n_clicks")
    new_t, _ = cb(0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, [1], "", s.id,
                  [0, 1], transforms)
    assert new_t["0"]["x"] == x0 + 1 and new_t["1"]["x"] == x1 + 1
    assert s.transforms[0]["x"] == x0 + 1  # session state updated too

    zmax = max(t.get("z", 0) for t in s.transforms.values())
    with_ctx("z-up-btn.n_clicks")
    new_t, _ = cb(0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1.0, [1], "", s.id, [0],
                  dict(new_t))
    assert new_t["0"]["z"] == zmax + 1

    zmin = min(t.get("z", 0) for t in s.transforms.values())
    with_ctx("z-down-btn.n_clicks")
    new_t, _ = cb(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1.0, [1], "", s.id, [1],
                  dict(new_t))
    assert new_t["1"]["z"] == zmin - 1

    base = s.transforms[0]["rot90"]
    with_ctx("rot-cw-btn.n_clicks")
    new_t, _ = cb(0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1.0, [1], "", s.id, [0],
                  dict(new_t))
    assert new_t["0"]["rot90"] == (base + 3) % 4  # screen-clockwise
    base2 = s.transforms[0]["rot90"]
    with_ctx("rot-ccw-btn.n_clicks")
    new_t, _ = cb(0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1.0, [1], "", s.id, [0],
                  dict(new_t))
    assert new_t["0"]["rot90"] == (base2 + 1) % 4  # screen-counter-clockwise

    # multi-drag queue: one gesture commits every moved tile (2026-12-01c)
    import json
    x2, x3 = s.transforms[0]["x"], s.transforms[1]["x"]
    with_ctx("transform-queue-in.value")
    q = json.dumps({"p": [[0, x2 + 5, 11], [1, x3 + 7, 12]], "n": 1})
    new_t, _ = cb(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, [1], q, s.id, [0, 1],
                  dict(new_t))
    assert new_t["0"]["x"] == x2 + 5 and new_t["0"]["y"] == 11
    assert new_t["1"]["x"] == x3 + 7 and new_t["1"]["y"] == 12


def test_apply_cal_flips_row_badge(tmp_path, monkeypatch):
    # row badge must update when Apply is clicked (2026-12-01c)
    from types import SimpleNamespace
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import app as ui_app
    s = tgm.setup_session(tmp_path)
    s.cal[0] = {"m": None, "q": None, "provenance": "none"}  # force uncalibrated
    ui_app.store._sessions[s.id] = s
    app = build_app()
    key = next(k for k, v in app.callback_map.items()
               if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
               == "_apply_cal")
    cb = _raw_callback(app, key)

    def with_ctx(prop_id):
        monkeypatch.setattr(
            ui_app, "callback_context",
            SimpleNamespace(triggered=[{"prop_id": prop_id, "value": 1}]))

    with_ctx('{"index":0,"type":"apply-cal"}.n_clicks')
    statuses, figs, badge_txt, badge_style, glob, dis = cb(
        s.id, [1, 0], [None, None], ["0.01", "0.05"], ["0.05", "0.1"], [[], []])
    assert "calibrated (manual)" in str(badge_txt[0])
    assert badge_style[0] == {"color": "#6c6"}
    from dash import no_update
    assert badge_txt[1] is no_update  # untouched tile stays no_update
    assert "All calibrated" in str(glob)
    ui_app.store._sessions.pop(s.id, None)


def test_apply_cal_adc_toggle(tmp_path, monkeypatch):
    """spec-ax checkbox switches the spectrum x-axis E(keV) <-> ADC channel
    (2026-12-01d) so a bad calibration can be redone off the raw peaks."""
    from types import SimpleNamespace
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import app as ui_app
    from dash import no_update
    s = tgm.setup_session(tmp_path)  # both tiles calibrated
    ui_app.store._sessions[s.id] = s
    app = build_app()
    key = next(k for k, v in app.callback_map.items()
               if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
               == "_apply_cal")
    cb = _raw_callback(app, key)

    def with_ctx(prop_id, value):
        monkeypatch.setattr(
            ui_app, "callback_context",
            SimpleNamespace(triggered=[{"prop_id": prop_id, "value": value}]))

    # toggle ON: raw ADC axis, x from channel 0
    with_ctx('{"index":0,"type":"spec-ax"}.value', ["adc"])
    statuses, figs, *_ = cb(s.id, [0, 0], [["adc"], []], [None, None], [None, None],
                            [[], []])
    fig = figs[0]
    assert fig is not no_update
    assert "ADC" in str(fig.layout.xaxis.title.text)
    assert abs(fig.data[0].x[0] - 0.0) < 1e-9
    assert figs[1] is no_update  # other tile untouched
    # toggle OFF: back to the calibrated energy axis
    with_ctx('{"index":0,"type":"spec-ax"}.value', [])
    statuses, figs, *_ = cb(s.id, [0, 0], [None, None], [None, None], [[], []],
                            [[], []])
    assert "keV" in str(figs[0].layout.xaxis.title.text)
    ui_app.store._sessions.pop(s.id, None)


def test_apply_cal_refpoints_fit(tmp_path, monkeypatch):
    """2 reference points + empty m/q -> fit from the points (2026-12-01f).

    Regression for the user bug: after the 2026-12-01d spec-ax input
    shifted the callback params, m/q received the spec-ax list and the
    fit never ran -> 'm/q: Expected a number, got []'.
    """
    from types import SimpleNamespace
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import app as ui_app
    s = tgm.setup_session(tmp_path)
    s.cal[0] = {"m": None, "q": None, "provenance": "none"}  # no metadata calib
    ui_app.store._sessions[s.id] = s
    app = build_app()
    key = next(k for k, v in app.callback_map.items()
               if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
               == "_apply_cal")
    cb = _raw_callback(app, key)
    monkeypatch.setattr(
        ui_app, "callback_context",
        SimpleNamespace(triggered=[{"prop_id": '{"index":0,"type":"apply-cal"}.n_clicks',
                                    "value": 1}]))
    # two reference points within the fixture's 60-channel depth, m/q left
    # empty -> must fit from the points (user's file is 500 deep: 42->3.692,
    # 133->10.551 keV; the channel numbers don't matter to this code path).
    # (ALL-State shape: list per tile, each tile data = list of [ch, keV] pairs)
    statuses, figs, badge_txt, *_ = cb(
        s.id, [1, 0], [[], []], ["", ""], ["", ""],
        [[[10, "3.692"], [40, "10.551"]], []])
    assert "Expected a number" not in str(statuses[0])
    assert s.cal[0]["provenance"] == "fit"
    assert "calibrated (fit)" in str(badge_txt[0])
    ui_app.store._sessions.pop(s.id, None)


def test_clear_session_frees_state(tmp_path):
    """clear_session really frees the in-RAM session state (2026-12-01d)."""
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import logic
    s = tgm.setup_session(tmp_path)
    s.last_output = ("out.npz", str(tmp_path / "out.npz"))
    s.last_meta = ("out.metadata.json", str(tmp_path / "out.metadata.json"))
    logic.clear_session(s)
    assert s.cubes == [] and s.cube_names == [] and s.cal == {}
    assert s.transforms == {} and s.align_ready is False
    assert s.window is None and s.entries == []
    assert s.local_directory is None and s.webdav_password is None
    assert s.last_output is None and s.last_meta is None
    assert s.id  # the tab token survives


def test_refresh_restore_rebuilds_stage_ui(tmp_path):
    """Refresh restore (2026-12-01): a token trigger WITHOUT a button click
    rebuilds the stage 4 UI from a live session that is already aligned
    (positions kept, no re-cascade) and the stage 2/3 rows from the opened
    cubes. Re-clicking "Align maps" must also not reset the alignment."""
    import test_generate_mosaic as tgm
    from xrf_mosaic.ui import app as ui_app
    from xrf_mosaic.ui import logic
    s = tgm.setup_session(tmp_path)
    ui_app.store._sessions[s.id] = s
    app = build_app()
    try:
        def raw(name):
            k = next(k for k, v in app.callback_map.items()
                     if getattr(v["callback"], "__wrapped__",
                                v["callback"]).__name__ == name)
            return _raw_callback(app, k)

        out = raw("_align")(s.id, None)
        (alert, note, status, opts, gen_dis, transforms,
         anchor_opts, ovl_a_opts, ovl_b_opts) = out
        assert len(opts) == 2, opts
        assert gen_dis is False
        assert transforms[str(1)]["x"] == s.transforms[1]["x"], "positions must be kept"

        out5 = raw("_open")(s.id, None, [], "greys_r", True, None, None)
        assert len(out5) == 5 and len(out5[1]) == 2, "two restored cube rows"

        x_before = s.transforms[1]["x"]
        b = logic.begin_alignment(s)
        assert b["status"] == "ok" and "already active" in b["pitch_note"]
        assert s.transforms[1]["x"] == x_before, "no re-cascade on re-click"
    finally:
        ui_app.store._sessions.pop(s.id, None)


def _buttons_in_layout():
    """(id, children) for every html.Button with an id in the layout
    (walks the live component tree — to_plotly_json() does not recurse
    into children in this Dash version)."""
    from dash.html import Button
    from xrf_mosaic.ui import build_app

    out = []
    stack = [build_app().layout]
    while stack:
        node = stack.pop()
        if isinstance(node, Button) and node.id:
            out.append((node.id, node.children))
        ch = getattr(node, "children", None)
        if isinstance(ch, (list, tuple)):
            stack.extend(x for x in ch if not isinstance(x, str))
        elif ch is not None and not isinstance(ch, str):
            stack.append(ch)
    return out


def test_zorder_buttons_english():
    """z-order buttons labeled in English (2026-12-01g: 'Move Up'/'Move
    Down' — the old '▲ sopra'/'▼ sotto' were the last Italian control
    labels)."""
    btns = dict(_buttons_in_layout())
    assert btns["z-up-btn"] == "▲ Move Up"
    assert btns["z-down-btn"] == "▼ Move Down"
    assert "sopra" not in btns["z-up-btn"] and "sotto" not in btns["z-down-btn"]


def test_reload_rearms_download_buttons(tmp_path):
    """Page load re-arms the persistent download buttons from server state
    (2026-12-01g): the user's 'Generate mosaic' wrote the file to disk but
    the UI update never arrived (and a plain refresh loses the armed
    button). The server record (s.last_output / s.last_meta) is the source
    of truth, so the token trigger (n=0) must restore href+label+style."""
    import test_generate_mosaic as tgm
    from dash import no_update
    from xrf_mosaic.ui import app as ui_app
    from xrf_mosaic.ui import logic
    s = tgm.setup_session(tmp_path)
    p = tmp_path / "out.npz"
    out = logic.generate_mosaic(s, "npz", str(p))
    assert out["status"] == "ok", out
    s.last_output = (p.name, str(p.resolve()))
    mp = tmp_path / "out.metadata.json"
    mp.write_text("{}", encoding="utf-8")
    s.last_meta = (mp.name, str(mp.resolve()))
    ui_app.store._sessions[s.id] = s
    app = build_app()
    try:
        def raw(name):
            k = next(k for k, v in app.callback_map.items()
                     if getattr(v["callback"], "__wrapped__",
                                v["callback"]).__name__ == name)
            return _raw_callback(app, k)

        # token trigger without a click: both buttons re-arm
        alert, href, children, style = raw("_generate")(s.id, None, "npz", "out",
                                                        str(tmp_path))
        assert alert is no_update  # the status text is not faked
        assert href == f"/download/{s.id}/out.npz"
        assert "out.npz" in children
        assert style["color"] == "#7f7"  # armed look, not the dead #666

        malert, mhref, mchildren, mstyle = raw("_export_meta")(s.id, None, "out",
                                                               str(tmp_path))
        assert malert is no_update
        assert mhref == f"/download/{s.id}/out.metadata.json"
        assert "out.metadata.json" in mchildren

        # deleted file on disk: button must NOT re-arm (no dead links)
        p.unlink()
        alert, href, children, style = raw("_generate")(s.id, None, "npz", "out",
                                                        str(tmp_path))
        assert href is no_update and style is no_update
    finally:
        ui_app.store._sessions.pop(s.id, None)


def test_reload_rearms_nothing_without_session():
    """Unknown token + no click: pure no_updates (no crash, no fake state)."""
    from dash import no_update
    app = build_app()
    k = next(k for k, v in app.callback_map.items()
             if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
             == "_generate")
    cb = _raw_callback(app, k)
    assert cb("no-such-token", None, "npz", "out", "/tmp") == (no_update,) * 4
    k2 = next(k for k, v in app.callback_map.items()
              if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
              == "_export_meta")
    cb2 = _raw_callback(app, k2)
    assert cb2("no-such-token", None, "out", "/tmp") == (no_update,) * 4


def test_multi_output_error_returns_are_flat():
    """Browser E2E 2026-12-02: every early-error return must be flat.

    The five multi-output callbacks used to return a 2-element tuple
    `(alert, (no_update,) * k)` on error while declaring 4-6 outputs.
    Dash rejects that with SchemaLengthValidationError -> HTTP 500 instead
    of showing the alert. Each error path must return exactly one value per
    declared output: the alert first, no_update everywhere else.
    """
    from dash import no_update
    import dash.html as html

    app = build_app()

    def by_name(name):
        k = next(k for k, v in app.callback_map.items()
                 if getattr(v["callback"], "__wrapped__", v["callback"]).__name__
                 == name)
        return _raw_callback(app, k), len(app.callback_map[k]["output"])

    # (callback, args that force the error path with a fresh session)
    cases = [
        (by_name("_fetch"), ("probe-tok", 1, "no/such/dir", None, None, None, False)),
        (by_name("_open"), ("probe-tok", 1, [], None, True, None, None)),
        (by_name("_align"), ("probe-tok", 1)),
        (by_name("_export_meta"), ("probe-tok", 1, "m", "")),
        (by_name("_generate"), ("probe-tok", 1, "npz", "x", "")),
    ]
    for (cb, n_out), args in cases:
        res = cb(*args)
        assert len(res) == n_out, (getattr(cb, "__name__", cb), res)
        for v in res:
            assert not isinstance(v, (list, tuple)), (
                "nested structure leaks into Dash output", getattr(cb, "__name__", cb)
            )
        alert, rest = res[0], res[1:]
        assert isinstance(alert, html.Div), (getattr(cb, "__name__", cb), type(alert))
        assert isinstance(alert.children, str) and alert.children.strip(), "alert text empty"
        # Everything else is untouched (no_update) — except open-btn.disabled,
        # which the _fetch error path deliberately re-arms (True).
        assert all(v is no_update or isinstance(v, bool) for v in rest), (
            getattr(cb, "__name__", cb), rest
        )


# ---------------------------------------------------------------------------
# M3 — Optimise placing / Undo / Inspect overlap (logic + callback level)
# ---------------------------------------------------------------------------

def _make_pattern(h: int, w: int) -> np.ndarray:
    """2-D multi-frequency integer-count pattern. The x and y periods are
    incommensurate (no nonzero integer shift reproduces the pattern), so the
    masked cross-correlation has a single 1.0 peak at the true shift — no
    aliasing plateau, unlike integer-period textures.

    Two frequencies per axis, all axis-aligned: a (x+y) diagonal term would
    let the best-x profile absorb y-error along the anti-diagonal, widening
    each 1-D axis profile past the identifiability ridge
    (DEFAULT_IDENTIFIABLE_RIDGE). A single frequency per axis still leaves a
    periodic copy of that wave inside the ±32 search window (2×11.3 ≈ 23 px),
    producing a secondary lobe up to ~0.97 off the true shift; adding a second
    incommensurate frequency per axis breaks that copy and keeps the 1-D axis
    profiles unimodal (measured: unique 1.0 peak, runner-up ≤ 0.97 on-axis,
    x/y ridge widths 3)."""
    y, x = np.mgrid[0:h, 0:w]
    p = (50.0
         + 15.0 * np.sin(2 * np.pi * x / 12.7)
         + 6.0 * np.sin(2 * np.pi * x / 8.9 + 0.9)
         + 12.0 * np.cos(2 * np.pi * y / 11.3)
         + 5.0 * np.cos(2 * np.pi * y / 6.4 + 1.3))
    return np.rint(p)


def _shifted(pattern: np.ndarray, rx: int, ry: int) -> np.ndarray:
    """Content of the second tile: the copy of ``pattern`` that aligns with
    it when the tile's top-left sits at canvas offset (rx, ry) relative to
    the first tile's top-left (rx, ry are x, y pixels). The copy is
    zero-padded outside the source; those pixels are unacquired."""
    h, w = pattern.shape
    out = np.zeros_like(pattern)
    u0, v0 = max(0, -ry), max(0, -rx)
    u1, v1 = min(h, h - ry), min(w, w - rx)
    out[u0:u1, v0:v1] = pattern[u0 + ry:u1 + ry, v0 + rx:v1 + rx]
    return out


def _write_pattern_cube(dir_path, name, pattern2d, m, q, d, mask=None):
    from pathlib import Path
    from xrfraw import Dataset, write_dataset
    h, w = pattern2d.shape
    counts = np.repeat(pattern2d[..., None].astype(np.uint16), d, axis=2)
    if mask is None:
        mask = np.ones((h, w), dtype=bool)
    meta = {
        "format": "data-only", "source_file": name, "n_channels": d,
        "dtype": "uint16", "n_events": int(counts.sum()),
        "software": "test", "created_utc": "2026-01-01T00:00:00Z",
        "calibration": {"m": m, "q": q, "convention": "bin-mean"},
        "grid": {"x_min": 0.0, "x_step": 1.0, "y_min": 0.0, "y_step": 1.0},
        "units": {"x": "pixel", "y": "pixel"},
    }
    ds = Dataset(img=counts, channel=np.arange(d, dtype=np.uint32),
                 x_axis=np.arange(w, dtype=np.float64),
                 y_axis=np.arange(h, dtype=np.float64),
                 mask=mask, metadata=meta, source_file=name,
                 n_events=int(counts.sum()),
                 energy=m * np.arange(d, dtype=np.float64) + q,
                 calibration_m=m, calibration_q=q, calibrated=True)
    return write_dataset(ds, Path(dir_path) / name, fmt="npz", overwrite=True)


def _m3_session(tmp_path, rx: int = 7, ry: int = -5):
    """Two aligned tiles: tile 1's content is tile 0's shifted so the true
    relative placement is (rx, ry) in (x, y) pixels. Tile 1's zero-filled
    border is unacquired, plus a rectangular unacquired hole in its interior
    that lands inside the overlap (exercises the mask -> NaN display path).
    Tiles are 80x100 so the overlap stays above
    registration.DEFAULT_MIN_OVERLAP (2500 px) through the search."""
    m, q, d, h, w = 0.01, 0.05, 60, 80, 100
    pa = _make_pattern(h, w)
    pb = _shifted(pa, rx, ry)
    pb[30:36, 40:56] = 0                            # unacquired hole in B
    _write_pattern_cube(tmp_path, "p1.npz", pa, m, q, d)
    _write_pattern_cube(tmp_path, "p2.npz", pb, m, q, d, mask=pb > 0)
    s = Session()
    s.local_directory = str(tmp_path)
    s.entries = [{"name": "p1.npz", "href": None, "size": 1},
                 {"name": "p2.npz", "href": None, "size": 1}]
    out = logic.open_selected(s, ["p1.npz", "p2.npz"])
    assert out["status"] == "ok", out
    assert logic.apply_calibration(s, 0, "0.01", "0.05", [])["status"] == "ok"
    assert logic.apply_calibration(s, 1, "0.01", "0.05", [])["status"] == "ok"
    assert logic.begin_alignment(s)["status"] == "ok"
    return s


def test_m3_optimise_proposal_is_pure(tmp_path):
    s = _m3_session(tmp_path)                       # true relative pos: (7, -5)
    logic.set_transform(s, 1, {"x": 10, "y": -7})   # start 3 px off
    before = {i: dict(t) for i, t in s.transforms.items()}
    out = logic.optimise_placing(s, scope="selected", selected=[1],
                                 anchor=0, radius=32)
    assert out["status"] == "ok", out
    assert out["n_pairs"] >= 1
    t1 = next(t for t in out["per_tile"] if t["i"] == 1)
    assert t1["moved"] is True and (t1["dx"], t1["dy"]) == (-3, 2)
    # Pure: the session is untouched until the user applies.
    assert s.transforms == before
    assert s.undo_snapshot is None
    assert s.pending_proposal is not None
    assert s.pending_proposal["positions"]["1"] == [7, -5]


def test_m3_apply_snapshots_and_undo_restores(tmp_path):
    s = _m3_session(tmp_path)
    logic.set_transform(s, 1, {"x": 10, "y": -7})
    before = {i: dict(t) for i, t in s.transforms.items()}
    logic.optimise_placing(s, scope="selected", selected=[1], anchor=0, radius=32)
    out = logic.apply_proposal(s)
    assert out["status"] == "ok" and out["moved"], out
    assert s.transforms[1]["x"] == 7 and s.transforms[1]["y"] == -5
    assert s.pending_proposal is None
    assert s.undo_snapshot == before
    ver = s.transforms_ver
    out = logic.undo_placing(s)
    assert out["status"] == "ok"
    assert s.transforms == before
    assert s.undo_snapshot is None
    assert s.transforms_ver == ver + 1
    assert logic.undo_placing(s)["status"] == "error"  # single Undo target


def test_m3_manual_edit_invalidates_undo(tmp_path):
    s = _m3_session(tmp_path)
    logic.set_transform(s, 1, {"x": 10, "y": -7})
    logic.optimise_placing(s, scope="selected", selected=[1], anchor=0, radius=32)
    logic.apply_proposal(s)
    assert s.undo_snapshot is not None
    logic.set_transform(s, 1, {"x": 9})             # manual edit after Apply
    assert s.undo_snapshot is None
    assert logic.undo_placing(s)["status"] == "error"


def test_m3_stale_proposal_refused(tmp_path):
    s = _m3_session(tmp_path)
    logic.set_transform(s, 1, {"x": 10, "y": -7})
    logic.optimise_placing(s, scope="selected", selected=[1], anchor=0, radius=32)
    logic.set_transform(s, 1, {"x": 11})            # edit while pending (race)
    out = logic.apply_proposal(s)
    assert out["status"] == "error" and "re-run" in out["error"]
    assert s.pending_proposal is None
    assert s.transforms[1]["x"] == 11               # untouched


def test_m3_scope_validation(tmp_path):
    s = _m3_session(tmp_path)
    assert logic.optimise_placing(s, scope="selected", selected=[],
                                  anchor=0, radius=32)["status"] == "error"
    assert logic.optimise_placing(s, scope="selected", selected=[0, 1],
                                  anchor=0, radius=32)["status"] == "error"
    assert logic.optimise_placing(s, scope="selected", selected=[0],
                                  anchor=0, radius=32)["status"] == "error"
    assert logic.optimise_placing(s, scope="selected", selected=[5],
                                  anchor=0, radius=32)["status"] == "error"
    assert logic.optimise_placing(s, scope="bad", selected=[1],
                                  anchor=0, radius=32)["status"] == "error"


def test_m3_all_scope_keeps_anchor(tmp_path):
    s = _m3_session(tmp_path)
    logic.set_transform(s, 1, {"x": 10, "y": -7})
    out = logic.optimise_placing(s, scope="all", anchor=0, radius=32)
    assert out["status"] == "ok", out
    t0 = next(t for t in out["per_tile"] if t["i"] == 0)
    assert t0["moved"] is False and (t0["dx"], t0["dy"]) == (0, 0)
    t1 = next(t for t in out["per_tile"] if t["i"] == 1)
    assert (t1["dx"], t1["dy"]) == (-3, 2)


def test_m3_inspect_overlap_native(tmp_path):
    s = _m3_session(tmp_path, rx=7, ry=-5)
    logic.set_transform(s, 1, {"x": 500, "y": 500})
    assert logic.inspect_overlap(s, 0, 1)["status"] == "error"
    logic.set_transform(s, 1, {"x": 7, "y": -5})    # true overlap
    out = logic.inspect_overlap(s, 0, 1)
    assert out["status"] == "ok", out
    assert out["full_overlap"] == [7, 0, 93, 75]
    ma, mb = out["map_a"], out["map_b"]
    assert ma.shape == mb.shape == (75, 93)
    # Tile 1's interior unacquired hole (crop rows 25:31, cols 40:56)
    # renders as NaN; everywhere else both tiles agree exactly.
    assert np.isnan(mb[27, 45]) and np.isfinite(ma[27, 45])
    ok = ~np.isnan(mb)
    assert ok.any() and np.allclose(ma[ok], mb[ok])
    assert int((~ok).sum()) == 6 * 16               # exactly the hole
    # Zoom halves the ROI about its centre.
    out2 = logic.inspect_overlap(s, 0, 1, zoom=2)
    assert out2["status"] == "ok"
    exp_h = max(1, int(round(75 / 2)))
    exp_w = max(1, int(round(93 / 2)))
    assert out2["map_a"].shape == (exp_h, exp_w)
    assert out2["roi"] != out["roi"]
    # A windowed map (same window on both sides) still agrees in the overlap.
    s.window = ("w", 0.30, 0.05)
    out3 = logic.inspect_overlap(s, 0, 1)
    assert out3["status"] == "ok"
    ok3 = ~np.isnan(out3["map_b"])
    assert np.allclose(out3["map_a"][ok3], out3["map_b"][ok3])
    assert "keV" in out3["summary"]
    s.window = None


def test_m3_inspect_overlap_window_override(tmp_path):
    # 2026-12-03: ovl-line picker — an explicit window decouples the
    # overlap view from the canvas window.
    s = _m3_session(tmp_path, rx=7, ry=-5)
    logic.set_transform(s, 1, {"x": 7, "y": -5})
    s.window = ("canvas-line", 0.50, 0.05)
    out = logic.inspect_overlap(s, 0, 1, window=("ovl-line", 0.30, 0.05))
    assert out["status"] == "ok", out
    assert "ovl-line" in out["summary"]
    assert "canvas-line" not in out["summary"]
    # no explicit window -> follows the canvas
    out2 = logic.inspect_overlap(s, 0, 1)
    assert "canvas-line" in out2["summary"]


def test_m3_ovl_zoom_sync_and_line(tmp_path):
    # 2026-12-03: synchronized box zoom (either heatmap drives both) and
    # the ovl-line callback wiring.
    from dash import no_update
    from xrf_mosaic.ui import app as ui_app
    s = _m3_session(tmp_path)
    ui_app.store._sessions[s.id] = s
    app = build_app()
    try:
        def raw(name):
            k = next(k for k, v in app.callback_map.items()
                     if getattr(v["callback"], "__wrapped__",
                                v["callback"]).__name__ == name)
            return _raw_callback(app, k)

        logic.set_transform(s, 1, {"x": 7, "y": -5})
        fig, alert = raw("_inspect_overlap")(1, s.id, 0, 1, 1,
                                             None, None, None, None, None)
        assert fig is not None and "overlap" in str(alert.children)

        sync = raw("_ovl_zoom_sync")
        base = fig.to_plotly_json()
        # box zoom on the top heatmap -> all three rows follow
        relayout = {"xaxis.range[0]": 10.0, "xaxis.range[1]": 30.0,
                    "yaxis.range[0]": 5.0, "yaxis.range[1]": 20.0,
                    "xaxis.autorange": False, "yaxis.autorange": False}
        fig2 = sync(relayout, base)
        for ax in ("xaxis", "xaxis2", "xaxis3"):
            assert fig2.layout[ax].range == (10.0, 30.0)
            assert fig2.layout[ax].autorange is False
        for ax in ("yaxis", "yaxis2", "yaxis3"):
            assert fig2.layout[ax].range == (5.0, 20.0)
            assert fig2.layout[ax].autorange is False
        # box zoom on the bottom heatmap -> same propagation
        relayout2 = {"xaxis2.range[0]": 1.0, "xaxis2.range[1]": 2.0,
                     "yaxis2.range[0]": 3.0, "yaxis2.range[1]": 4.0}
        fig3 = sync(relayout2, base)
        assert fig3.layout.xaxis.range == (1.0, 2.0)
        assert fig3.layout.xaxis3.range == (1.0, 2.0)
        assert fig3.layout.yaxis.range == (3.0, 4.0)
        assert fig3.layout.yaxis3.range == (3.0, 4.0)
        # double-click: plotly sends only autorange flags, no range keys
        dbl = {"xaxis.autorange": True, "yaxis.autorange": True}
        fig4 = sync(dbl, fig2.to_plotly_json())
        assert fig4 is not None
        for ax in ("xaxis", "xaxis2", "xaxis3",
                   "yaxis", "yaxis2", "yaxis3"):
            assert fig4.layout[ax].autorange is True
        # re-zoom after a reset must re-sync: a stale autorange flag must
        # be cleared, otherwise plotly ignores the new range (2026-12-03)
        stale = {"xaxis": {"autorange": True, "range": (0.0, 100.0)},
                 "xaxis2": {"autorange": True}, "xaxis3": {"autorange": True},
                 "yaxis": {"autorange": True}, "yaxis2": {"autorange": True},
                 "yaxis3": {"autorange": True}}
        fig5 = sync({"xaxis.range[0]": 12.0, "xaxis.range[1]": 18.0,
                     "yaxis.range[0]": 4.0, "yaxis.range[1]": 7.0},
                    {**fig4.to_plotly_json(), "layout": stale})
        for ax in ("xaxis", "xaxis2", "xaxis3"):
            assert fig5.layout[ax].range == (12.0, 18.0)
            assert fig5.layout[ax].autorange is False
        for ax in ("yaxis", "yaxis2", "yaxis3"):
            assert fig5.layout[ax].range == (4.0, 7.0)
            assert fig5.layout[ax].autorange is False
        # unrelated or empty relayouts -> no_update
        assert sync(None, base) is no_update
        assert sync({"hoverlabel.font.size": 12}, base) is no_update

        # ovl-line: explicit element overrides the canvas window
        s.window = ("canvas-line", 0.50, 0.05)
        line = ui_app._LINE_OPTIONS[0]["value"]
        fig4, alert4 = raw("_inspect_overlap")(1, s.id, 0, 1, 1,
                                               None, None, None, None, line)
        assert fig4 is not None
        assert line in str(alert4.children)
        assert "canvas-line" not in str(alert4.children)
    finally:
        ui_app.store._sessions.pop(s.id, None)


def test_m3_callbacks_end_to_end(tmp_path):
    from xrf_mosaic.ui import app as ui_app
    s = _m3_session(tmp_path)
    ui_app.store._sessions[s.id] = s
    app = build_app()
    try:
        def raw(name):
            k = next(k for k, v in app.callback_map.items()
                     if getattr(v["callback"], "__wrapped__",
                                v["callback"]).__name__ == name)
            return _raw_callback(app, k)

        logic.set_transform(s, 1, {"x": 10, "y": -7})
        alert, apply_dis = raw("_optimise")(1, s.id, [1], "selected", 0, 32)
        assert apply_dis is False
        assert s.pending_proposal is not None
        assert "Apply proposal" in str(alert.children)

        transforms, alert2, apply_dis2 = raw("_apply_optimise")(1, s.id)
        assert transforms["1"]["x"] == 7 and transforms["1"]["y"] == -5
        assert apply_dis2 is True
        assert s.undo_snapshot is not None
        assert raw("_undo_state")(s.id, None) is False

        transforms2, alert3 = raw("_undo")(1, s.id)
        assert transforms2["1"]["x"] == 10 and transforms2["1"]["y"] == -7
        assert raw("_undo_state")(s.id, None) is True

        logic.set_transform(s, 1, {"x": 7, "y": -5})
        fig, alert4 = raw("_inspect_overlap")(1, s.id, 0, 1, 1,
                                              None, None, None, None, None)
        assert fig is not None and len(fig.data) == 3  # A, B, difference
        assert "overlap" in str(alert4.children)
    finally:
        ui_app.store._sessions.pop(s.id, None)


def test_m3_layout_ids_present():
    ids = _layout_ids()
    for cid in ("opt-scope", "opt-anchor", "opt-radius", "opt-btn",
                "opt-apply", "undo-btn", "opt-status", "ovl-a", "ovl-b",
                "ovl-zoom", "ovl-line", "ovl-btn", "ovl-x", "ovl-y",
                "ovl-w", "ovl-h",
                "ovl-graph", "ovl-status"):
        assert cid in ids, f"missing M3 control {cid}"
