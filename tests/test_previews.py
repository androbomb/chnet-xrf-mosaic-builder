"""Regression tests for previews.spectrum_series (float-index crash).

The block arrays must be integer: with a calibrated energy axis the
blocks index into the energy array, and float arrays raise
``IndexError: arrays used as indices must be of integer type``.
"""

import numpy as np

from xrf_mosaic.ui import previews


def _cube(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 100, size=shape).astype(np.uint32)


def test_spectrum_calibrated_short_energy():
    # n <= MAX_SPECTRUM_POINTS path (the crash path)
    counts = _cube((10, 12, 256))
    energy = 0.01 * np.arange(256) + 0.05
    x, y = previews.spectrum_series(counts, energy=energy)
    assert x.shape == y.shape == (256,)
    assert np.allclose(x, energy)
    assert y.sum() == counts.sum()


def test_spectrum_uncalibrated_mq():
    counts = _cube((8, 8, 64))
    x, y = previews.spectrum_series(counts, m=0.012, q=0.1)
    assert x.shape == y.shape == (64,)
    assert np.allclose(x, 0.012 * np.arange(64) + 0.1)
    assert y.sum() == counts.sum()


def test_total_map_raw_preserves_counts_and_shape():
    counts = _cube((300, 200, 64), seed=2)
    m = previews.total_map_raw(counts)
    assert m.shape == (300, 200)
    assert m.dtype == np.float64
    assert m.sum() == counts.sum()  # block-summed, counts preserved


def test_total_map_raw_block_reduces_large_maps():
    counts = _cube((700, 400, 16), seed=3)
    m = previews.total_map_raw(counts)
    assert m.shape == (3, 2)  # ceil(700/320)=3, ceil(400/320)=2
    assert m.sum() == counts.sum()


def test_total_map_raw_single_axis_not_transposed():
    # regression: column-only reduction used to transpose the map
    z2d = np.zeros((700, 100))
    z2d[600, 90] = 5.0  # bottom-right feature
    counts = np.zeros((700, 100, 4), dtype=np.uint32)
    counts[:, :, 0] = z2d.astype(np.uint32)
    m = previews.total_map_raw(counts)
    assert m.shape == (3, 100)
    assert m[2, 90] == 5.0  # feature stays bottom-right


def test_total_map_raw_small_passthrough():
    counts = _cube((50, 60, 32), seed=4)
    m = previews.total_map_raw(counts)
    assert m.shape == (50, 60)
    assert np.allclose(m, counts.sum(axis=2))


def test_spectrum_blocksummed_preserves_counts():
    # n > MAX_SPECTRUM_POINTS path (block-summed)
    D = 1500
    counts = _cube((4, 5, D), seed=1)
    energy = 0.005 * np.arange(D) + 0.02
    x, y = previews.spectrum_series(counts, energy=energy, max_points=100)
    assert len(y) <= 100
    assert y.sum() == counts.sum()
    # x labels are mean energies of each channel block -> strictly increasing
    assert np.all(np.diff(x) > 0)


def test_window_weights_fractional_boundaries():
    # m=1, q=0 -> bin centres 0..99, edges -0.5, 0.5, ..., 99.5
    # window [10, 20) covers bin 10 (half), 11..19 (full), 20 (half)
    w = previews.window_weights(100, 10.0, 20.0, m=1.0, q=0.0)
    assert w.shape == (100,)
    assert w[10] == 0.5 and w[20] == 0.5
    assert np.all(w[11:20] == 1.0)
    assert w[:10].sum() == 0.0 and w[21:].sum() == 0.0
    assert w.sum() == 10.0


def test_window_weights_full_range_all_ones():
    w = previews.window_weights(64, -0.5, 63.5, m=1.0, q=0.0)
    assert np.all(w == 1.0)


def test_window_weights_energy_grid_branch():
    energy = 0.5 + 0.01 * np.arange(100)  # bin 0 extent 0.495-0.505, bin 1 0.505-0.515
    w = previews.window_weights(100, 0.505, 0.515, energy=energy)
    assert w.shape == (100,)
    assert w[0] == 0.0  # shared edge point has zero measure
    assert w[1] == 1.0  # bin 1 fully inside the window
    assert w.sum() == 1.0