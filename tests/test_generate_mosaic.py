"""M5 integration: full logic pipeline on synthetic calibrated cubes.

Exercises open -> calibrate (fit + manual) -> align -> generate -> read-back
without a browser or network, using only the pure logic layer and xrfraw
writers/readers.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from xrfraw import Dataset, write_dataset

from xrf_mosaic.data import load_cube
from xrf_mosaic.ui import logic
from xrf_mosaic.ui.session import Session

H, W, D = 40, 50, 60
M, Q = 0.01, 0.05


def make_calibrated_cube(dir_path, name: str, seed: int,
                         hot: tuple[int, ...] | None = None):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 10, (H, W, D)).astype(np.uint32)
    if hot is not None:
        # Phase-I MEDIUM-05: a value beyond float32's exact-integer range (2^24)
        counts[hot] = 16_777_217
    meta = {
        "format": "data-only", "source_file": name, "n_channels": D,
        "dtype": "uint32", "n_events": int(counts.sum()),
        "software": "test", "created_utc": "2026-01-01T00:00:00Z",
        "calibration": {"m": M, "q": Q, "convention": "bin-mean"},
        "grid": {"x_min": 0.0, "x_step": 1.0, "y_min": 0.0, "y_step": 1.0},
        "units": {"x": "pixel", "y": "pixel"},
    }
    ds = Dataset(img=counts, channel=np.arange(D, dtype=np.uint32),
                 x_axis=np.arange(W, dtype=np.float64),
                 y_axis=np.arange(H, dtype=np.float64),
                 mask=np.ones((H, W), dtype=bool), metadata=meta,
                 source_file=name, n_events=int(counts.sum()),
                 energy=M * np.arange(D, dtype=np.float64) + Q,
                 calibration_m=M, calibration_q=Q, calibrated=True)
    return write_dataset(ds, dir_path / name, fmt="npz", overwrite=True)


def _load(s: Session, names):
    s.entries = [{"name": n, "href": None, "size": 1} for n in names]
    out = logic.open_selected(s, names)
    assert out["status"] == "ok", out
    return out


def setup_session(tmp_path, hot: bool = False) -> Session:
    make_calibrated_cube(tmp_path, "t1.npz", 0,
                         hot=(5, 6, 7) if hot else None)
    make_calibrated_cube(tmp_path, "t2.npz", 1)
    s = Session()
    s.local_directory = str(tmp_path)
    _load(s, ["t1.npz", "t2.npz"])
    # tile 0: exact two-point reference fit (m, q by construction)
    out0 = logic.apply_calibration(
        s, 0, None, None, [(0, Q), (D - 1, M * (D - 1) + Q)])
    assert out0["status"] == "ok" and out0["provenance"] == "fit", out0
    assert abs(out0["m"] - M) < 1e-9 and abs(out0["q"] - Q) < 1e-9
    # tile 1: manual m/q
    out1 = logic.apply_calibration(s, 1, "0.01", "0.05", [])
    assert out1["status"] == "ok" and out1["provenance"] == "manual", out1
    out = logic.begin_alignment(s)
    assert out["status"] == "ok", out
    return s


def test_generate_mosaic_roundtrip(tmp_path):
    s = setup_session(tmp_path)
    # slide tile 1 so it overlaps tile 0
    assert logic.set_transform(s, 1, {"x": 10, "y": 5})["status"] == "ok"
    out = logic.generate_mosaic(s, "npz", str(tmp_path / "out.npz"))
    assert out["status"] == "ok", out
    assert (tmp_path / "out.npz").exists()
    assert out["shape"] == [H + 5, W + 10, D]
    assert out["origin_xy"] == [0, 0]
    v = out["verification"]
    assert all(v[k] for k in ("counts_exact", "energy_ok", "mask_ok",
                              "total_counts_ok")), out
    assert out["coverage_max"] == 2  # overlap region touched by both tiles


def test_generate_mosaic_refuses_existing_output(tmp_path):
    s = setup_session(tmp_path)
    (tmp_path / "out.npz").write_bytes(b"sentinel")
    out = logic.generate_mosaic(s, "npz", str(tmp_path / "out.npz"))
    assert out["status"] == "error" and "exists" in out["error"]
    assert (tmp_path / "out.npz").read_bytes() == b"sentinel"


def test_generate_mosaic_without_alignment_errors(tmp_path):
    make_calibrated_cube(tmp_path, "t1.npz", 2)
    s = Session()
    s.local_directory = str(tmp_path)
    _load(s, ["t1.npz"])
    out = logic.generate_mosaic(s, "npz", str(tmp_path / "x.npz"))
    assert out["status"] == "error"
    assert not (tmp_path / "x.npz").exists()


def test_generate_mosaic_unknown_format_rejected(tmp_path):
    s = setup_session(tmp_path)
    out = logic.generate_mosaic(s, "csv", str(tmp_path / "x.csv"))
    assert out["status"] == "error" and "format" in out["error"]


@pytest.mark.parametrize("fmt,ext", [("npz", ".npz"), ("h5", ".h5"),
                                     ("ome", ".ome.tiff"), ("fits", ".fits")])
def test_generate_mosaic_all_formats(tmp_path, fmt, ext):
    s = setup_session(tmp_path)
    assert logic.set_transform(s, 1, {"x": 10, "y": 5})["status"] == "ok"
    out = logic.generate_mosaic(s, fmt, str(tmp_path / ("out" + ext)))
    assert out["status"] == "ok", out
    assert out["shape"] == [H + 5, W + 10, D]
    v = out["verification"]
    assert all(v[k] for k in ("counts_exact", "energy_ok", "mask_ok",
                              "total_counts_ok")), out
    cube = load_cube(str(tmp_path / ("out" + ext)))
    assert cube.array.shape == (H + 5, W + 10, D)
    assert abs(cube.calibration_m - M) < 1e-9
    assert abs(cube.calibration_q - Q) < 1e-9

def test_final_output_path_derives_extension():
    from xrf_mosaic.ui import logic
    p = logic.final_output_path("mosaic", "npz")
    assert p.endswith(".npz") and p.startswith("mosaic")
    # a typed extension is stripped, never double-kept
    p = logic.final_output_path("mosaic.ome.tif", "npz")
    assert p.endswith(".npz") and ".tif" not in p
    # and the chosen format's extension wins over what the user typed
    p = logic.final_output_path("mosaic.ome.tif", "ome")
    assert p.startswith("mosaic") and p.endswith((".ome.tif", ".ome.tiff"))
    try:
        logic.final_output_path("  ", "npz")
        assert False, "empty name must raise"
    except ValueError:
        pass
    try:
        logic.final_output_path("mosaic", "xyz")
        assert False, "unknown format must raise"
    except ValueError:
        pass
    # out_dir (server-side, 2026-12-01c): prepended when given
    assert logic.final_output_path("mosaic", "npz", "/tmp/xx") == "/tmp/xx/mosaic.npz"
    assert logic.final_output_path("mosaic", "npz", "  ") == "mosaic.npz"


def test_export_metadata_json_and_xml(tmp_path):
    """Metadata-only export (request 2026-12-01): JSON + XML both parse and
    carry the per-input file/transform provenance."""
    s = setup_session(tmp_path)
    assert logic.set_transform(s, 1, {"x": 10, "y": 5})["status"] == "ok"
    out = logic.export_metadata(s, str(tmp_path / "meta"))
    assert out["status"] == "ok", out
    jp, xp = out["paths"]
    import json
    import xml.etree.ElementTree as ET
    from pathlib import Path
    meta = json.loads(Path(jp).read_text())
    ins = meta["provenance"]["inputs"]
    assert [t["name"] for t in ins] == ["t1.npz", "t2.npz"]
    assert ins[1]["transform"]["x"] == 10 and ins[1]["transform"]["y"] == 5
    assert ins[0]["transform"]["rot90"] == 0
    root = ET.parse(xp).getroot()
    assert root.tag == "xrf_mosaic_metadata"
    assert root.find("provenance") is not None
    assert root.find("grid") is not None
    # refuses to overwrite existing metadata files
    err = logic.export_metadata(s, str(tmp_path / "meta"))
    assert err["status"] == "error" and "exists" in err["error"]


def test_transform_rejects_fractional_x(tmp_path):
    # Phase-I MEDIUM-03: int(2.7) used to truncate to 2 silently; the
    # offset must be rejected and left unchanged.
    s = setup_session(tmp_path)
    before = dict(s.transforms[0])
    out = logic.set_transform(s, 0, {"x": 2.7})
    assert out["status"] == "error", out
    assert s.transforms[0] == before


def test_transform_partial_patch_is_atomic(tmp_path):
    # Phase-I MEDIUM-03: a later invalid field must not leave the earlier
    # valid fields already written (cur[key] = value mutated live).
    s = setup_session(tmp_path)
    before = dict(s.transforms[0])
    out = logic.set_transform(s, 0, {"x": 7, "opacity": 2.0})
    assert out["status"] == "error", out
    assert s.transforms[0] == before, "partial mutation leaked"


def test_transform_opacity_accepts_floats(tmp_path):
    # 2026-12-03: opacity is a float field [0,1] — the integer-pixel check
    # must not apply to it (the 0.05-step slider sent 0.8 and was rejected
    # with "must be an integer").
    s = setup_session(tmp_path)
    out = logic.set_transform(s, 0, {"opacity": 0.8})
    assert out["status"] == "ok", out
    assert s.transforms[0]["opacity"] == 0.8
    assert logic.set_transform(s, 0, {"opacity": 0.0})["status"] == "ok"
    assert logic.set_transform(s, 0, {"opacity": 1.0})["status"] == "ok"
    before = dict(s.transforms[0])
    assert logic.set_transform(s, 0, {"opacity": 1.5})["status"] == "error"
    assert logic.set_transform(s, 0, {"opacity": -0.1})["status"] == "error"
    assert logic.set_transform(s, 0, {"x": 2.7})["status"] == "error"
    assert s.transforms[0] == before


def test_transform_flags_need_true_booleans(tmp_path):
    # Phase-I MEDIUM-03: bool('false') is True in Python — text/ints must
    # not coerce into flip flags.
    s = setup_session(tmp_path)
    before = dict(s.transforms[0])
    out = logic.set_transform(s, 0, {"flip_x": "false"})
    assert out["status"] == "error", out
    assert s.transforms[0] == before
    # and real booleans keep working
    ok = logic.set_transform(s, 0, {"flip_x": True})
    assert ok["status"] == "ok" and s.transforms[0]["flip_x"] is True


def test_transform_rejects_nan_inf(tmp_path):
    s = setup_session(tmp_path)
    before = dict(s.transforms[0])
    assert logic.set_transform(s, 0, {"opacity": float("nan")})["status"] == "error"
    assert logic.set_transform(s, 0, {"x": float("inf")})["status"] == "error"
    assert s.transforms[0] == before


def test_metadata_recreate_string_matches_pipeline(tmp_path):
    # Phase-I MEDIUM-04: _oriented() applies np.rot90 (counter-clockwise)
    # first and the flips AFTER the rotation — the documented recipe
    # ("clockwise 90deg", "pre-rotate flips") described a different pipeline.
    s = setup_session(tmp_path)
    out = logic.export_metadata(s, str(tmp_path / "meta"))
    assert out["status"] == "ok", out
    rec = json.loads(
        (tmp_path / "meta.metadata.json").read_text()
    )["provenance"]["algorithm"]["recreate"]
    assert "counter-clockwise" in rec, rec
    assert "post-rotate" in rec, rec
    assert "pre-rotate" not in rec


def test_metadata_source_energy_edges_per_scan(tmp_path):
    # Phase-I MEDIUM-04: each input is rebinned from ITS OWN calibration
    # (energy_bin_edges(D, m_i, q_i)); the metadata used to record the
    # global union range for every input.
    from xrf_mosaic.processing import energy_bin_edges
    s = setup_session(tmp_path)
    out = logic.export_metadata(s, str(tmp_path / "meta"))
    assert out["status"] == "ok", out
    meta = json.loads((tmp_path / "meta.metadata.json").read_text())
    D = meta["n_channels"]
    inputs = meta["provenance"]["inputs"]
    ranges = {tuple(t["source_energy_edges"]) for t in inputs}
    assert len(ranges) == len(inputs), "expected distinct per-scan ranges"
    for t in inputs:
        e = energy_bin_edges(D, t["applied_m"], t["applied_q"])
        assert t["source_energy_edges"] == [float(e[0]), float(e[-1])], t
    # and the target grid is determined by the metadata alone:
    # linspace(min per-scan e0, max per-scan eD, D+1)
    e0 = min(t["source_energy_edges"][0] for t in inputs)
    e1 = max(t["source_energy_edges"][1] for t in inputs)
    cal = meta["calibration"]
    assert abs(cal["m"] - (e1 - e0) / D) < 1e-9
    assert abs(cal["q"] - (e0 + (e1 - e0) / (2 * D))) < 1e-9


def test_fits_high_value_counts_roundtrip_exact(tmp_path):
    # Phase-I MEDIUM-05: the audit claimed the FITS contract was float32
    # (lossy above 2^24). The xrfraw writer stores uint32 natively (BZERO
    # offset) and the read-back keeps uint32, so 2^24+1 must round-trip
    # EXACTLY in both FITS and NPZ.
    s = setup_session(tmp_path, hot=True)
    for fmt in ("fits", "npz"):
        out = logic.generate_mosaic(s, fmt, str(tmp_path / f"out.{fmt}"))
        assert out["status"] == "ok", out
        v = out["verification"]
        assert v["counts_exact"] is True, v
        assert v["total_counts_ok"] is True, v


def test_fits_export_does_not_claim_float32_loss(tmp_path):
    # Phase-I MEDIUM-05: the payload note claimed "FITS output is float32
    # (precision loss vs float64 mosaic)" — the writer stores uint32
    # natively and the mosaic itself is uint32, so the UX must not suggest
    # the counts are lossy.
    s = setup_session(tmp_path)
    out = logic.generate_mosaic(s, "fits", str(tmp_path / "out.fits"))
    assert out["status"] == "ok", out
    assert not out.get("note"), out.get("note")


def test_export_metadata_does_not_merge(tmp_path, monkeypatch):
    # Phase-I HIGH-02: a metadata-only export needs the geometry only
    # (extent, grid, edges) — it must not run a full merge, and n_events
    # is null because the mosaic was never computed.
    import json
    from pathlib import Path
    s = setup_session(tmp_path)
    assert logic.set_transform(s, 1, {"x": 10, "y": 5})["status"] == "ok"
    calls = []
    orig = logic.merge_tiles
    monkeypatch.setattr(logic, "merge_tiles",
                        lambda *a, **k: calls.append(1) or orig(*a, **k))
    out = logic.export_metadata(s, str(tmp_path / "meta_nomerge"))
    assert out["status"] == "ok", out
    assert not calls, "export_metadata ran a full merge"
    meta = json.loads(Path(out["paths"][0]).read_text())
    assert meta["n_events"] is None


def test_generate_sidecar_replaces_stale_metadata(tmp_path):
    """2026-12-01g regression: the sidecar next to a generated file must be
    rewritten from the SAME state used to build the mosaic, so it can never
    describe an older transform (the user's stale .metadata.xml problem)."""
    import json
    from pathlib import Path

    s = setup_session(tmp_path)
    base = str(tmp_path / "out")

    # State A: place tile 1 at (10, 5), export a metadata-only sidecar.
    assert logic.set_transform(s, 1, {"x": 10, "y": 5})["status"] == "ok"
    out_a = logic.export_metadata(s, base)
    assert out_a["status"] == "ok", out_a
    side_json, side_xml = out_a["paths"]
    meta_a = json.loads(Path(side_json).read_text())
    assert meta_a["provenance"]["inputs"][1]["transform"]["x"] == 10

    # State B: move tile 1 again (canvas edited after the metadata export),
    # then generate the mosaic. The sidecar must now reflect state B.
    assert logic.set_transform(s, 1, {"x": 22, "y": 7})["status"] == "ok"
    gen = logic.generate_mosaic(s, "npz", base + ".npz")
    assert gen["status"] == "ok", gen
    assert (tmp_path / "out.npz").exists()

    meta_b = json.loads(Path(side_json).read_text())
    tb = meta_b["provenance"]["inputs"][1]["transform"]
    assert tb["x"] == 22 and tb["y"] == 7, "sidecar not refreshed by generate"
    # The XML sidecar is refreshed from the same state too.
    import xml.etree.ElementTree as ET
    root = ET.parse(side_xml).getroot()
    items = root.find("provenance").find("inputs").findall("item")
    assert items[1].find("transform/x").text == "22"
    assert items[1].find("transform/y").text == "7"
