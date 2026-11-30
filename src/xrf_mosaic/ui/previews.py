"""Server-rendered preview computations (pure NumPy, no Dash, no PNG I/O).

ui_spec: imagery is server-rendered 2D tiles from integrated windows; no raw
cubes go to the client. Previews are count-conserving where it matters:
block-sum downsampling for maps, bin-overlap (fractional boundary bins) for
line integration — the 1-D version of ``conservative_rebin``.
"""
from __future__ import annotations

import numpy as np

MAX_PREVIEW_SIDE = 320
MAX_SPECTRUM_POINTS = 1000


def _block_reduce(a: np.ndarray, max_side: int) -> np.ndarray:
    """Block-sum each axis down to <= max_side (counts preserved exactly)."""
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        if n <= max_side:
            continue
        blocks = int(np.ceil(n / max_side))
        parts = np.array_split(out, blocks, axis=axis)
        out = np.array([p.sum(axis=axis) for p in parts])
        if axis == 1:
            # stack puts the block index on axis 0; for a column split the
            # blocks are columns, so transpose back to (rows, col-blocks)
            out = out.T
    return out


def _to_u8_image(a: np.ndarray) -> np.ndarray:
    """Nonnegative counts -> uint8 via log1p scaling (0 stays black)."""
    a = np.asarray(a, dtype=np.float64)
    peak = a.max()
    if peak <= 0:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.round(np.log1p(a) / np.log1p(peak) * 255).astype(np.uint8)


def total_map(counts: np.ndarray, max_side: int = MAX_PREVIEW_SIDE) -> np.ndarray:
    """Total counts over all channels, block-reduced to the preview grid."""
    return _to_u8_image(_block_reduce(counts.sum(axis=2), max_side))


def total_map_raw(counts: np.ndarray, max_side: int = MAX_PREVIEW_SIDE) -> np.ndarray:
    """Total counts over all channels, block-reduced (counts preserved).

    Float, unscaled: for interactive map figures where log/min/max are
    applied at render time (unlike :func:`total_map`, which is a final
    log1p-scaled uint8 image).
    """
    return _block_reduce(counts.sum(axis=2), max_side).astype(np.float64)


def window_weights(n_bins: int, lo: float, hi: float,
                   energy: np.ndarray | None = None,
                   m: float | None = None, q: float | None = None) -> np.ndarray:
    """Fractional overlap of each bin's energy extent with [lo, hi) keV.

    Bins are histogram intervals with edges at midpoints between adjacent
    channel energies (edges extend half a bin beyond the first/last centre).
    This is the 1-D version of the conservative rebin rule, so boundary bins
    contribute proportionally and the total inside the window is exact for
    piecewise-uniform density.
    """
    if lo >= hi:
        raise ValueError("Window low edge must be below high edge")
    if energy is not None:
        c = np.asarray(energy, dtype=np.float64)
    elif m is not None and q is not None:
        if m <= 0:
            raise ValueError("Calibration requires m > 0")
        c = m * np.arange(n_bins, dtype=np.float64) + q
    else:
        raise ValueError("Provide either an energy grid or m/q")
    if c.shape != (n_bins,) or not np.all(np.diff(c) > 0):
        raise ValueError("Energy grid must have one increasing value per bin")
    mid = (c[:-1] + c[1:]) / 2
    # scalars must be wrapped in their own arrays: np.concatenate of
    # [scalar, array, scalar] raises under numpy>=2 (inhomogeneous shape)
    edges = np.concatenate(
        [[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]]
    )
    lo_e, hi_e = edges[:-1], edges[1:]
    ov = np.maximum(0.0, np.minimum(hi_e, hi) - np.maximum(lo_e, lo))
    width = hi_e - lo_e
    w = ov / width
    if w.sum() <= 0:
        raise ValueError("Window does not overlap the cube energy range")
    return w


def line_map(counts: np.ndarray, lo: float, hi: float,
             energy: np.ndarray | None = None, m: float | None = None, q: float | None = None,
             max_side: int = MAX_PREVIEW_SIDE) -> np.ndarray:
    """Counts integrated over [lo, hi) keV with fractional boundary bins."""
    w = window_weights(counts.shape[-1], lo, hi, energy=energy, m=m, q=q)
    return _to_u8_image(_block_reduce(counts @ w, max_side))


def spectrum_series(counts: np.ndarray, energy: np.ndarray | None = None,
                    m: float | None = None, q: float | None = None,
                    max_points: int = MAX_SPECTRUM_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Full-field spectrum (sum over pixels); x = keV when calibrated.

    When deeper than ``max_points`` the profile is block-summed (counts
    preserved) and each output point is labelled by the mean energy of its
    channel block.
    """
    full = counts.shape[-1]
    prof = counts.sum(axis=(0, 1)).astype(np.float64)
    n = prof.size
    if n > max_points:
        blocks = [b.astype(np.int64) for b in np.array_split(np.arange(full), int(np.ceil(n / max_points)))]
        prof = np.array([prof[b].sum() for b in blocks])
    else:
        blocks = [np.array([i], dtype=np.int64) for i in range(full)]
    if energy is not None:
        c = np.asarray(energy, dtype=np.float64)
        if c.size != full:
            raise ValueError("Energy grid length must match cube depth")
        x = np.array([c[b].mean() for b in blocks])
    elif m is not None and q is not None:
        x = m * np.array([b.mean() for b in blocks]) + q
    else:
        x = np.array([b.mean() for b in blocks])
    return x, prof