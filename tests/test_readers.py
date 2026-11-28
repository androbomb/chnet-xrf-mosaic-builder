"""M1 reader tests: four-format round trips, budget checks, malformed inputs.

Real-file tests run only when XRF_MOSAIC_TEST_FILES (colon-separated paths)
is set; otherwise they are skipped (synthetic files are NOT format
interoperability proof, docs/test_plan.md).
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from xrf_mosaic.data import MAX_CUBE_BYTES, load_cube, to_tile

H, W, D = 3, 5, 8
M, Q = 0.0125, 0.003
COUNTS = (np.arange(H * W * D, dtype=np.uint32).reshape(H, W, D) * 7 + 1)
MASK = np.ones((H, W), dtype=bool)
MASK[0, 0] = MASK[2, 4] = False
AX = lambda n, step=1.0: np.arange(n, dtype=np.float64) * step


def _dataset():
    from xrfraw import Dataset
    meta = {"format": "data-only", "source_file": "synthetic", "n_channels": D,
            "dtype": "uint32", "n_events": int(COUNTS.sum()),
            "software": "xrf-mosaic-test", "created_utc": "2026-11-28T00:00:00Z",
            "calibration": {"m": M, "q": Q, "provenance": "user"},
            "grid": {"x_min": 0.0, "x_step": 2.5, "y_min": 0.0, "y_step": 2.5},
            "units": {"x": "um", "y": "um"}}
    return Dataset(img=COUNTS.copy(), channel=np.arange(D, dtype=np.uint32),
                   x_axis=AX(W), y_axis=AX(H), mask=MASK.copy(), metadata=meta,
                   source_file="synthetic", n_events=int(COUNTS.sum()),
                   energy=M * AX(D) + Q, calibration_m=M, calibration_q=Q, calibrated=True)


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    from xrfraw import write_dataset
    out = {}
    for fmt, name in [("h5", "cube.h5"), ("npz", "cube.npz"),
                      ("ome", "cube.ome.tiff"), ("fits", "cube.fits")]:
        p = tmp_path_factory.mktemp("cube") / name
        write_dataset(_dataset(), p, fmt=fmt)
        out[fmt] = p
    return out


def test_round_trip_all_formats(written):
    for fmt, path in written.items():
        c = load_cube(path)
        assert c.array.shape == (H, W, D), fmt
        assert np.issubdtype(c.array.dtype, np.floating), fmt
        assert np.array_equal(c.array, COUNTS), f"counts mismatch in {fmt}"
        assert c.mask is not None and np.array_equal(c.mask, MASK), f"mask mismatch in {fmt}"
        assert c.energy is not None and np.allclose(c.energy, M * AX(D) + Q), fmt
        assert c.calibration_m == pytest.approx(M) and c.calibration_q == pytest.approx(Q), fmt


def test_budget_checked_before_allocation(tmp_path):
    """A .npz whose img.npy header declares a 4 GiB cube must be rejected
    from the header alone, before any data is materialized."""
    buf = io.BytesIO()
    np.lib.format.write_array_header_2_0(
        buf, {"descr": np.dtype("uint32").descr, "fortran_order": False,
              "shape": (1024, 1024, 1024)})
    p = tmp_path / "bomb.npz"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("img.npy", buf.getvalue())
    with pytest.raises(ValueError, match="exceeds"):
        load_cube(p)


def test_budget_on_real_sized_file(tmp_path, written):
    """The synthetic 3x5x8 cube (480 B expanded) must blow a 100 B budget."""
    with pytest.raises(ValueError, match="exceeds"):
        load_cube(written["npz"], max_bytes=100)


def test_npz_missing_img(tmp_path):
    p = tmp_path / "noimg.npz"
    np.savez(p, wrong=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="missing 'img' key"):
        load_cube(p)


def test_h5_missing_img(tmp_path):
    import h5py
    p = tmp_path / "noimg.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("other", data=np.zeros(2))
    with pytest.raises(ValueError, match="missing 'img' dataset"):
        load_cube(p)


def test_2d_img_rejected(tmp_path):
    p = tmp_path / "flat.npz"
    np.savez(p, img=np.zeros((3, 5), dtype=np.uint32))
    with pytest.raises(ValueError, match="3-D"):
        load_cube(p)


def test_non_monotonic_energy_rejected(tmp_path):
    p = tmp_path / "badenergy.npz"
    np.savez(p, img=COUNTS.copy(), energy=[0.1, 0.2, 0.19, 0.4, 0.5, 0.6, 0.7, 0.8])
    with pytest.raises(ValueError, match="strictly increasing"):
        load_cube(p)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "cube.txt"
    p.write_text("nope")
    with pytest.raises(ValueError, match="unsupported XRF file"):
        load_cube(p)


def test_to_tile_calibrated(written):
    c = load_cube(written["npz"])
    t = to_tile(c, x=-2, y=3, rot90=1, flip_x=True)
    assert t.counts.shape == (H, W, D) and t.mask.shape == (H, W)
    assert (t.x, t.y, t.rot90, t.flip_x, t.flip_y) == (-2, 3, 1, True, False)
    assert t.m == pytest.approx(M) and t.q == pytest.approx(Q)


def test_to_tile_uncalibrated_refused(tmp_path):
    p = tmp_path / "raw.npz"
    np.savez(p, img=COUNTS.copy(), mask=MASK.copy())
    c = load_cube(p)
    assert c.calibration_m is None
    with pytest.raises(ValueError, match="not calibrated"):
        to_tile(c)


def test_to_tile_without_mask_assumes_full(tmp_path):
    p = tmp_path / "nocal.npz"
    np.savez(p, img=COUNTS.copy(), attrs=json.dumps(
        {"calibration_m": M, "calibration_q": Q, "metadata_json": "{}"}))
    c = load_cube(p)
    assert c.mask is None
    t = to_tile(c)
    assert t.mask.dtype == bool and t.mask.all()
    # the original cube is not modified; the UI can still see mask is None
    assert c.mask is None


@pytest.mark.skipif(not os.environ.get("XRF_MOSAIC_TEST_FILES"),
                    reason="set XRF_MOSAIC_TEST_FILES=colon:separated:paths for real-file I/O")
def test_real_files():
    for raw in os.environ["XRF_MOSAIC_TEST_FILES"].split(":"):
        path = Path(raw)
        assert path.is_file(), f"XRF_MOSAIC_TEST_FILES entry missing: {path}"
        c = load_cube(path)
        assert c.array.ndim == 3 and all(s > 0 for s in c.array.shape)
        assert np.issubdtype(c.array.dtype, np.floating)
        if c.mask is not None:
            assert c.mask.dtype == bool and c.mask.shape == c.array.shape[:2]
        if c.energy is not None:
            assert c.energy.shape == (c.array.shape[-1],)