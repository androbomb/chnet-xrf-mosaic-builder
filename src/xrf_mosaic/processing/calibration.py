"""Count-conserving energy redistribution between histogram bin grids.

Reference-point calibration (T15, M2) is vendored and adapted from
``xrf_visualizer.ui.app`` of dash-xrf-visualizer (MIT, (c) 2026 Alessandro
Bombini): same exact-2-point / OLS-3+ semantics and edge-tolerance rules,
with residuals added and no Dash imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationFit:
    """E[keV] = m*channel + q fitted from user reference points."""

    m: float
    q: float
    n_points: int
    max_abs_residual: float  # keV, worst |y - (m*x + q)| over the fit points


def energy_bin_edges(n_channels: int, m: float, q: float) -> np.ndarray:
    """Edges for centres E[k] = m*k + q, with m > 0 and units keV."""
    if not isinstance(n_channels, int) or n_channels < 1:
        raise ValueError("n_channels must be a positive integer")
    if not np.isfinite(m) or not np.isfinite(q) or m <= 0:
        raise ValueError("Energy calibration requires finite m>0 and finite q")
    return q + m * (np.arange(n_channels + 1, dtype=np.float64) - 0.5)


def conservative_rebin(counts: np.ndarray, source_edges: np.ndarray,
                       target_edges: np.ndarray) -> np.ndarray:
    """Redistribute counts by fractional interval overlap, on the last axis.

    Treat channels as histogram bins with piecewise-uniform count density.
    No claim of preservation of individual integer events: output is float64.
    Reject output ranges that truncate the source range.
    """
    data = np.asarray(counts)
    src = np.asarray(source_edges, dtype=np.float64)
    dst = np.asarray(target_edges, dtype=np.float64)
    if data.ndim < 1 or src.ndim != 1 or dst.ndim != 1:
        raise ValueError("Expected count array and 1-D bin edges")
    if len(src) != data.shape[-1] + 1 or len(dst) < 2:
        raise ValueError("Bin edges do not match count depth")
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        raise ValueError("Edges must be finite")
    if not np.all(np.diff(src) > 0) or not np.all(np.diff(dst) > 0):
        raise ValueError("Edges must be strictly increasing")
    tol = 1e-10 * max(1., abs(src[0]), abs(src[-1]))
    if dst[0] > src[0] + tol or dst[-1] < src[-1] - tol:
        raise ValueError("Target grid must contain entire source energy range")
    if not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
        raise ValueError("Counts must be real numeric values")
    if np.any(data < 0) or not np.all(np.isfinite(data)):
        raise ValueError("Counts must be nonnegative and finite")
    if np.any(data > 2**53):
        raise ValueError("Counts exceed float64 exact-integer safety limit")

    flat = np.asarray(data, dtype=np.float64).reshape(-1, data.shape[-1])
    out = np.zeros((flat.shape[0], len(dst) - 1), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(src[:-1], src[1:])):
        j = max(0, min(len(dst) - 2, int(np.searchsorted(dst, lo, side="right") - 1)))
        while j < len(dst) - 1 and dst[j] < hi:
            width = max(0., min(hi, dst[j + 1]) - max(lo, dst[j]))
            if width:
                out[:, j] += flat[:, i] * (width / (hi - lo))
            j += 1
    return out.reshape(data.shape[:-1] + (len(dst) - 1,))


# --------------------------------------------------------------------------
# Reference-point calibration (T15)
# --------------------------------------------------------------------------

def parse_decimal(value) -> float:
    """Parse a numeric string, accepting ',' or '.' as the decimal separator.

    User input from the calibration form may use a comma decimal separator;
    both are normalized before conversion. Raises ValueError on non-numeric.
    """
    s = str(value).strip().replace(",", ".")
    try:
        f = float(s)
    except ValueError:
        raise ValueError(f"Expected a number, got {value!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return f


def parse_calibration_point(channel, energy) -> dict:
    """Validate one reference point: integer channel in [0, n), finite energy.

    Channel is accepted as int or an integral string/float; energy may be a
    comma-decimal string. Returns ``{"channel": int, "energy": float}``.
    """
    try:
        x = float(channel)
    except (TypeError, ValueError):
        raise ValueError(f"Channel must be an integer, got {channel!r}") from None
    if not math.isfinite(x) or not x.is_integer() or x < 0:
        raise ValueError(f"Channel must be a non-negative integer, got {channel!r}")
    y = parse_decimal(energy)
    return {"channel": int(x), "energy": y}


def fit_calibration(points, n_channels: int | None = None) -> CalibrationFit:
    """Fit E = m*channel + q from (channel, energy) reference points.

    points: sequence of (channel, energy) pairs (energy may be a string with
    comma or dot decimal). Two distinct points give the exact line; three or
    more use ordinary least squares (residuals reported). Requires at least
    two distinct channels, finite values and a positive slope; if
    n_channels is given, every channel must lie in [0, n_channels).
    """
    pts = [parse_calibration_point(c, e) for c, e in points]
    if len(pts) < 2:
        raise ValueError("Add at least two channel/energy points")
    x = np.asarray([p["channel"] for p in pts], dtype=np.float64)
    y = np.asarray([p["energy"] for p in pts], dtype=np.float64)
    if n_channels is not None and (x.min() < 0 or x.max() >= n_channels):
        raise ValueError(f"Channels must lie in [0, {n_channels})")
    if np.unique(x).size < 2:
        raise ValueError("Channels must include at least two distinct values")
    if len(pts) == 2:
        m = (y[1] - y[0]) / (x[1] - x[0])
    else:
        m = float(np.polyfit(x, y, 1)[0])
    q = float(y.mean() - m * x.mean())
    if not math.isfinite(m) or m <= 0 or not math.isfinite(q):
        raise ValueError("Calibration slope must be positive and coefficients finite")
    residual = float(np.max(np.abs(y - (m * x + q))))
    return CalibrationFit(m=float(m), q=q, n_points=len(pts), max_abs_residual=residual)


def fit_energy_grid(grid) -> tuple[float, float, float]:
    """Least-squares (m, q, max_abs_residual_keV) of E = m*i + q on a grid.

    Used by the UI to warn when a file energy grid is not uniform: a
    calibrated mosaic assumes a linear channel->energy mapping, and the
    max residual quantifies how far the stored grid is from it.
    """
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size < 2 or not np.all(np.isfinite(g)):
        raise ValueError("Energy grid must be a finite 1-D array with >= 2 points")
    if not np.all(np.diff(g) > 0):
        raise ValueError("Energy grid must be strictly increasing")
    idx = np.arange(g.size, dtype=np.float64)
    m, q = np.polyfit(idx, g, 1)
    m, q = float(m), float(q)
    if not math.isfinite(m) or m <= 0 or not math.isfinite(q):
        raise ValueError("Fitted energy grid is not a valid positive-slope calibration")
    residual = float(np.max(np.abs(g - (m * idx + q))))
    return m, q, residual


def line_channel_range(line_energy, width, m, q, n_channels, energy=None):
    """Half-open ADC channel interval [start, end) for a centered keV window.

    Vendored/adapted from xrf_visualizer (MIT). energy: optional file energy
    grid (keV); the window is inverted with np.searchsorted (exact for
    non-uniform grids). Otherwise E = m*i + q with a few-ulp edge tolerance
    so a channel center exactly on the edge is included, one just outside is
    not. Raises ValueError on invalid inputs or an empty interval.
    """
    m, q = float(m), float(q)
    line_energy = parse_decimal(line_energy)
    width = parse_decimal(width)
    if not (m > 0) or width <= 0:
        raise ValueError("Calibration must be valid (m>0) and width must be positive")
    lo, hi = line_energy - width / 2, line_energy + width / 2
    if energy is not None:
        grid = np.asarray(energy, dtype=np.float64)
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
        start = max(0, int(np.searchsorted(grid, lo - eps, side="left")))
        end = min(int(n_channels), int(np.searchsorted(grid, hi + eps, side="right")))
    else:
        lo_ch, hi_ch = (lo - q) / m, (hi - q) / m
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo_ch), abs(hi_ch))
        start = max(0, int(np.ceil(lo_ch - eps)))
        end = min(int(n_channels), int(np.floor(hi_ch + eps)) + 1)
    if start >= end:
        raise ValueError("Selected line and width do not overlap cube channels")
    return start, end
