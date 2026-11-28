"""Scaffold test for the rewritten M4 Dash app (four stages, no accordion).

The original scaffold (a four-section accordion) was replaced by the
stage-driven layout; these tests pin the invariants that matter for the
rest of the codebase instead.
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
    assert len(cmap) >= 9, "expected the full stage callback set to be registered"
    seen = {}
    for key, cb in cmap.items():
        outputs = cb.get("outputs") or []
        if isinstance(outputs, dict):
            outputs = [outputs]
        for out in outputs:
            ident = (out.get("id"), out.get("property"))
            assert ident not in seen, f"duplicate output {ident} (also in {seen[ident]})"
            seen[ident] = key