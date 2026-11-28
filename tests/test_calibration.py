import numpy as np
import pytest

from xrf_mosaic.processing import energy_bin_edges, conservative_rebin


def test_energy_centres_and_edges():
    np.testing.assert_allclose(energy_bin_edges(3, 0.5, 1.25), [1., 1.5, 2., 2.5])


def test_invalid_calibration():
    for m, q in [(0, 0), (-1, 0), (float('nan'), 0), (1, float('inf'))]:
        with pytest.raises(ValueError):
            energy_bin_edges(4, m, q)


def test_count_conservation_splitting_bins():
    src = np.array([0., 1., 2.])
    target = np.array([0., .5, 1.5, 2.])
    data = np.array([[[2., 6.]], [[0., 3.]]])
    result = conservative_rebin(data, src, target)
    np.testing.assert_allclose(result[0, 0], [1, 4, 3])
    np.testing.assert_allclose(result.sum(axis=-1), data.sum(axis=-1))


def test_count_conservation_coalescing_bins():
    result = conservative_rebin(np.array([5., 7., 9., 11.]),
                                np.arange(5.), np.array([0., 2., 4.]))
    np.testing.assert_allclose(result, [12., 20.])


def test_reject_energy_crop():
    with pytest.raises(ValueError, match="contain"):
        conservative_rebin(np.array([1, 2]), [0, 1, 2], [0.1, 2])


def test_reject_bad_bins_or_negative_counts():
    with pytest.raises(ValueError, match="increasing"):
        conservative_rebin(np.array([1, 2]), [0, 2, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="nonnegative"):
        conservative_rebin(np.array([1, -2]), [0, 1, 2], [0, 1, 2])


def test_identity_grid():
    raw = np.arange(24, dtype=np.uint32).reshape(2, 3, 4)
    edges = np.arange(5., dtype=float)
    np.testing.assert_array_equal(conservative_rebin(raw, edges, edges), raw)


def test_random_per_pixel_conservation_over_union_grid():
    rng = np.random.default_rng(20261128)
    data = rng.integers(0, 10000, size=(3, 5, 64), dtype=np.uint32)
    src = energy_bin_edges(64, 0.013, 0.01)
    target = np.linspace(src[0] - 0.04, src[-1] + 0.27, 65)
    rebinned = conservative_rebin(data, src, target)
    np.testing.assert_allclose(rebinned.sum(axis=-1), data.sum(axis=-1), rtol=1e-12, atol=1e-7)


def test_no_negative_or_unbounded_energy_centres():
    data = np.array([1., 0., 2.])
    with pytest.raises(ValueError, match="finite"):
        conservative_rebin(data, [0., 1., float('inf'), 3.], [0., 1., 2., 3.])
