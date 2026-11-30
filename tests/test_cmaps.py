"""Canvas colormap LUTs (cmaps.py): shape, endpoints, unknown names."""
import numpy as np
import pytest

from xrf_mosaic.ui.cmaps import cmap_lut


def test_lut_shape_and_dtype():
    for name in ("Jet", "Viridis"):
        lut = cmap_lut(name)
        assert lut.shape == (256, 3)
        assert lut.dtype == np.uint8


def test_jet_endpoints():
    j = cmap_lut("Jet")
    assert list(j[0]) == [0, 0, 255]      # blue
    assert j[127][1] == 255 and j[127][0] < 5 and j[127][2] < 5  # ~green
    assert list(j[255]) == [255, 0, 0]    # red


def test_viridis_endpoints():
    v = cmap_lut("Viridis")
    assert list(v[0]) == [68, 1, 84]
    assert list(v[255]) == [253, 231, 37]


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        cmap_lut("Nope")