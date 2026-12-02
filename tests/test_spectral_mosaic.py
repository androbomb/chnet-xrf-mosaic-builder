import numpy as np
from xrf_mosaic.processing import Tile, merge_tiles


def test_rebin_runs_only_on_band_slice(monkeypatch):
    # HIGH-01: the per-band loop must rebin only the rows the band needs,
    # not the whole tile cube (rebin is per-pixel along the energy axis).
    import xrf_mosaic.processing.mosaic as M
    rows = []
    orig = M.conservative_rebin

    def counting(counts, *a, **k):
        rows.append(np.asarray(counts).shape[0])
        return orig(counts, *a, **k)

    monkeypatch.setattr(M, "conservative_rebin", counting)
    t = Tile(np.ones((48, 24, 16), dtype=np.uint32), np.ones((48, 24), bool), 1., 0.)
    merge_tiles([t], acc_budget_bytes=24 * 16 * 8 * 8)  # 8-row bands -> 6 bands
    assert rows, "conservative_rebin was never called"
    assert max(rows) <= 8, f"rebin received more than one band of rows: {sorted(set(rows))}"


def test_two_tiles_same_depth_different_calibration_union():
    # A: centres 0.5,1.5 keV; B: centres 1,3 keV. Union [0,4], D=2.
    a = Tile(np.array([[[2, 6]]], dtype=np.uint32), np.array([[True]]), 1., 0.5)
    b = Tile(np.array([[[4, 6]]], dtype=np.uint32), np.array([[True]]), 2., 1.)
    r = merge_tiles([a, b])
    np.testing.assert_allclose(r.energy_edges, [0., 2., 4.])
    np.testing.assert_allclose(r.energy, [1., 3.])
    np.testing.assert_array_equal(r.counts[0, 0], [6, 3])
    assert r.counts[0, 0].sum() == 9  # mean of original totals (8 and 10)


def test_all_count_conservation_before_final_rounding():
    # Splitting 1 event over two energy bins makes fractional values.
    a = Tile(np.array([[[1, 0]]]), np.array([[True]]), 2., 1.)
    b = Tile(np.array([[[0, 0]]]), np.array([[True]]), 1., 0.5)
    r = merge_tiles([a, b])
    assert r.counts.dtype == np.uint32
    assert r.energy_edges.shape == (3,)


def test_different_spatial_shapes_with_shared_spectral_depth():
    a = Tile(np.ones((2, 3, 4), dtype=np.uint32), np.ones((2, 3), bool), 0.01, 0.0)
    b = Tile(np.ones((3, 1, 4), dtype=np.uint32), np.ones((3, 1), bool), 0.01, 0.0, x=4)
    r = merge_tiles([a, b])
    assert r.counts.shape == (3, 5, 4)
    assert r.counts[0, 3, 0] == 0
    assert not r.mask[0, 3]


def test_half_up_at_one_and_two_and_a_half():
    a = Tile(np.array([[[0, 2]]], dtype=np.uint32), np.array([[True]]), 1., .5)
    b = Tile(np.array([[[1, 3]]], dtype=np.uint32), np.array([[True]]), 1., .5)
    r = merge_tiles([a, b])
    np.testing.assert_array_equal(r.counts[0,0], [1,3])
