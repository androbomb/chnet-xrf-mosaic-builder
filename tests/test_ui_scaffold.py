"""Scaffold test for the M4 Dash app (four stages + export as <details>
accordions, open by default; stage-driven layout).

These tests pin the invariants that matter for the rest of the codebase.
"""
import pytest

pytest.importorskip("dash")

from xrf_mosaic.ui import build_app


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
                       "out-fmt", "out-path", "export-alert"):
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


def test_sections_are_open_by_default_accordions():
    """Each stage section is a native <details> (collapsible from the UI),
    open by default so first paint is unchanged."""
    from dash import html as dhtml
    # walk the component-instance tree (Dash 4.5 to_plotly_json() stringifies
    # children, so it cannot be walked as a dict tree)
    found = []
    stack = [build_app().layout]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if isinstance(n, dhtml.Details):
            found.append(n.open)
        ch = getattr(n, "children", None)
        if ch is None:
            continue
        if isinstance(ch, (list, tuple)):
            stack.extend(ch)
        else:
            stack.append(ch)
    assert len(found) == 5, f"expected 5 accordion sections, found {len(found)}"
    assert all(open_ for open_ in found), "sections must start open"


def _raw_callback(app, key):
    """The raw function behind a registered Dash callback (unwrapped)."""
    cb = app.callback_map[key]["callback"]
    return getattr(cb, "__wrapped__", cb)


def test_line_picker_search_and_free_kev_inputs_present():
    ids = _layout_ids()
    for cid in ("line-search", "line-dl", "win-center", "win-width"):
        assert cid in ids, f"missing line picker control {cid}"


def test_line_filter_callback():
    app = build_app()
    cb = _raw_callback(app, "line-dl.options")
    all_opts = cb(None)
    assert len(all_opts) > 300, "XRFlines should list hundreds of lines"
    pb = cb("Pb")
    assert pb, "searching 'Pb' should match Pb lines"
    assert all("Pb" in o["label"] for o in pb)
    assert any(o["value"] == "Pb (La)" for o in pb)
    assert cb("zzzz-nosuch-element") == []
    assert cb("  pb ") == pb, "search must be case-insensitive + trimmed"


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