"""T15: reference-point calibration fitting + decimal parsing (M2).

metadata-based m/q is covered by the M1 reader tests (m/q round trip from
file metadata); this file covers user reference points and the helpers the
M4 UI form will call.
"""
from __future__ import annotations

import numpy as np
import pytest

from xrf_mosaic.processing import (
    CalibrationFit,
    fit_calibration,
    fit_energy_grid,
    line_channel_range,
    parse_calibration_point,
    parse_decimal,
)


def test_parse_decimal_dot_and_comma():
    assert parse_decimal("0.537") == 0.537
    assert parse_decimal("0,537") == 0.537
    assert parse_decimal(" 1.638 ") == 1.638
    assert parse_decimal(5) == 5.0
    for bad in ("abc", "1.2.3", "", "nan", "inf"):
        with pytest.raises(ValueError):
            parse_decimal(bad)


def test_parse_calibration_point_valid_and_invalid():
    assert parse_calibration_point(100, "0.537") == {"channel": 100, "energy": 0.537}
    assert parse_calibration_point("300", "1,638") == {"channel": 300, "energy": 1.638}
    assert parse_calibration_point(100.0, 0.537) == {"channel": 100, "energy": 0.537}
    for ch in (100.5, -1, "abc", None, float("nan")):
        with pytest.raises(ValueError):
            parse_calibration_point(ch, 1.0)
    with pytest.raises(ValueError):
        parse_calibration_point(100, "xyz")


def test_fit_two_points_exact():
    fit = fit_calibration([(100, 0.537), (300, 1.638)])
    assert isinstance(fit, CalibrationFit)
    assert fit.m == pytest.approx((1.638 - 0.537) / 200)
    assert fit.q == pytest.approx(0.537 - fit.m * 100)
    assert fit.n_points == 2
    assert fit.max_abs_residual < 1e-15  # exact line up to 1 ulp (q from means)


def test_fit_three_plus_points_ols_with_residuals():
    # exact line m=0.005, q=0.1 plus small noise on one point
    pts = [(100, 0.6), (200, 1.1), (300, 1.605)]
    fit = fit_calibration(pts)
    x = np.array([100, 200, 300], dtype=np.float64)
    y = np.array([0.6, 1.1, 1.605])
    expected_m, expected_q = np.polyfit(x, y, 1)
    assert fit.m == pytest.approx(expected_m, rel=1e-12)
    assert fit.q == pytest.approx(expected_q, abs=1e-9)
    assert fit.n_points == 3
    assert fit.max_abs_residual > 0
    assert fit.max_abs_residual == pytest.approx(float(np.max(np.abs(y - (fit.m * x + fit.q)))))


def test_fit_malformed_refs():
    with pytest.raises(ValueError, match="at least two"):
        fit_calibration([(100, 0.5)])
    with pytest.raises(ValueError, match="distinct"):
        fit_calibration([(100, 0.5), (100, 0.6)])
    with pytest.raises(ValueError, match="positive"):
        fit_calibration([(100, 1.638), (300, 0.537)])  # negative slope
    with pytest.raises(ValueError, match="Channels must lie"):
        fit_calibration([(0, 0.1), (512, 1.0)], n_channels=512)
    with pytest.raises(ValueError):
        fit_calibration([(100, "abc"), (300, 1.0)])


def test_fit_energy_grid_uniform_vs_nonuniform():
    uniform = 0.003 + 0.0125 * np.arange(512)
    m, q, resid = fit_energy_grid(uniform)
    assert m == pytest.approx(0.0125, rel=1e-12)
    assert q == pytest.approx(0.003, abs=1e-10)
    assert resid < 1e-12

    nonuniform = uniform + 0.001 * np.sin(np.arange(512) / 10.0)
    m2, q2, resid2 = fit_energy_grid(nonuniform)
    assert resid2 > 1e-4  # UI will warn: grid not representable by m/k

    with pytest.raises(ValueError):
        fit_energy_grid([1.0, 1.0, 1.0])  # not strictly increasing
    with pytest.raises(ValueError):
        fit_energy_grid([1.0])  # too short


def test_line_channel_range_uniform_grid_edges():
    # m=0.01, q=0.0: channel centers 0.0, 0.01, ...; window 0.045..0.055
    start, end = line_channel_range(0.05, 0.01, m=0.01, q=0.0, n_channels=100)
    # centers strictly inside: 0.045..0.055 -> channels 5..5? center i*0.01
    # 0.045 -> i=4.5 not a center; centers 0.05 (i=5) inside; check inclusive edges:
    assert (start, end) == (5, 6)
    # boundary case: window edge exactly on a center -> that channel is included
    start, end = line_channel_range(0.05, 0.02, m=0.01, q=0.0, n_channels=100)
    # lo=0.04 exactly center i=4 -> included; hi=0.06 exactly center i=6 -> included
    assert (start, end) == (4, 7)


def test_line_channel_range_nonuniform_grid():
    grid = np.array([0.0, 0.01, 0.02, 0.04, 0.06, 0.09])
    start, end = line_channel_range(0.04, 0.02, m=0.01, q=0.0, n_channels=len(grid),
                                    energy=grid)
    # window 0.03..0.05: grid points 0.04 inside -> [3, 4)
    assert (start, end) == (3, 4)
    with pytest.raises(ValueError, match="do not overlap"):
        line_channel_range(1.0, 0.01, m=0.01, q=0.0, n_channels=len(grid), energy=grid)


def test_line_channel_range_invalid_inputs():
    with pytest.raises(ValueError):
        line_channel_range(0.05, 0.0, m=0.01, q=0.0, n_channels=100)
    with pytest.raises(ValueError):
        line_channel_range(0.05, 0.01, m=-0.01, q=0.0, n_channels=100)
    with pytest.raises(ValueError):
        line_channel_range("abc", 0.01, m=0.01, q=0.0, n_channels=100)