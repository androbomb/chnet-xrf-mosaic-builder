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