"""256-entry preview colormaps (numpy only).

The /tiles preview is a u8 image (0..255), so a colormap is applied by
direct LUT indexing. matplotlib is not a dependency of the preview
pipeline (see png.py); these are the same anchor points matplotlib
ships for jet/viridis, linearly interpolated over 256 steps.
"""
from __future__ import annotations

import numpy as np

__all__ = ["cmap_lut"]

_i = np.arange(256) / 255.0
# classic jet: blue -> cyan -> green -> yellow -> red
_r = np.interp(_i, [0, 0.25, 0.5, 0.75, 1], [0, 0, 0, 255, 255])
_g = np.interp(_i, [0, 0.25, 0.5, 0.75, 1], [0, 255, 255, 255, 0])
_b = np.interp(_i, [0, 0.25, 0.5, 0.75, 1], [255, 255, 0, 0, 0])
_JET = np.stack([_r, _g, _b], axis=1).round().astype(np.uint8)

_VIRIDIS_ANCHORS = [  # matplotlib viridis control points
    (0.000, (68, 1, 84)), (0.125, (71, 45, 122)), (0.250, (59, 82, 139)),
    (0.375, (44, 114, 142)), (0.500, (33, 145, 140)), (0.625, (39, 174, 129)),
    (0.750, (93, 201, 98)), (0.875, (170, 220, 50)), (1.000, (253, 231, 37)),
]
_VIRIDIS = np.stack(
    [np.interp(_i, [a[0] for a in _VIRIDIS_ANCHORS], [a[1][c] for a in _VIRIDIS_ANCHORS])
     for c in range(3)], axis=1).round().astype(np.uint8)

_LUTS = {"Jet": _JET, "Viridis": _VIRIDIS}


def cmap_lut(name: str) -> np.ndarray:
    """256x3 uint8 LUT for a Stage-4 canvas colormap name.

    Raises ValueError for unknown names (caller falls back to grey).
    """
    try:
        return _LUTS[name]
    except KeyError:
        raise ValueError(f"unknown canvas colormap {name!r}") from None