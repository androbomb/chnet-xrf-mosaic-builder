"""M5 integration: full logic pipeline on synthetic calibrated cubes.

Exercises open -> calibrate (fit + manual) -> align -> generate -> read-back
without a browser or network, using only the pure logic layer and xrfraw
writers/readers.
"""
from __future__ import annotations

import numpy as np
import pytest

from xrfraw import Dataset, write_dataset

from xrf_mosaic.data import load_cube
from xrf_mosaic.ui import logic
from xrf_mosaic.ui.session import Session

H, W, D = 40, 50, 60
M, Q = 0.01, 0.05


def make_calibrated_cube(dir_path, name: str, seed: int):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 10, (H, W, D)).astype(np.uint32)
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


def setup_session(tmp_path) -> Session:
    make_calibrated_cube(tmp_path, "t1.npz", 0)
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
