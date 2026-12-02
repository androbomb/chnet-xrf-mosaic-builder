"""Phase II M1: registration — 2-D feature extraction + pairwise shift matcher.

Synthetic pairs share one physical texture rendered through two DIFFERENT
calibrated ADC grids (m, q per tile) to exercise the identical-keV-window
rule. The real ragazzo-triste pair (local, gitignored) must reproduce the
Phase-II benchmark landscape: NCC ~0.924 at (-24,-14) with an x-axis ridge.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from xrf_mosaic.processing.mosaic import Tile, _oriented
from xrf_mosaic.processing.registration import (
    Constraint,
    choose_feature_windows,
    match_pair,
    solve_positions,
    tile_features,
)

PAD = 48
BAND1_KEV, BAND2_KEV = 41.5, 43.0
HELDOUT_KEV = 42.25
WINDOWS = (BAND1_KEV, BAND2_KEV)
HELDOUT = (HELDOUT_KEV,)
KEYS3 = ("total", "41.50keV", "43.00keV")
AREA1 = Path(__file__).parent.parent / "test_data/ragazzo_triste" / \
    "Ragazzo-triste_area1_altosx_38-90_calibrated.npz"
AREA2 = Path(__file__).parent.parent / "test_data/ragazzo_triste" / \
    "Ragazzo-triste_area2_tris_altodx_38-90_calibrated.npz"
requires_real_data = pytest.mark.skipif(not (AREA1.exists() and AREA2.exists()),
                                        reason="local real data not present")


def _blur(f, k=7, passes=3):
    w = np.ones((k, k)) / (k * k)
    for _ in range(passes):
        p = np.pad(f, k // 2, mode="edge")
        f = np.tensordot(w, np.lib.stride_tricks.sliding_window_view(p, (k, k)),
                         axes=([0, 1], [2, 3]))
    return f


def _y_profile(rng, height, k=7):
    """Smooth aperiodic 1-D profile (via the middle column of a blurred slab)."""
    return _blur(rng.random((height, 32)), k, 3)[:, 32 // 2]


def _textures(shape, rng, texture):
    """(total, b1, b2, b3): total-structure + three aperiodic band textures
    (b3 sits on the heldout line at 42.25 keV)."""
    h, w = shape
    if texture == "x_flat":          # structure varies along y only -> x-invariant
        total = np.repeat(_y_profile(rng, h)[:, None], w, axis=1)
        b1 = np.repeat(_y_profile(rng, h, 9)[:, None], w, axis=1)
        b2 = np.repeat(_y_profile(rng, h, 11)[:, None], w, axis=1)
        b3 = np.repeat(_y_profile(rng, h, 7)[:, None], w, axis=1)
    elif texture == "stripes_y":     # total: period-8 y-stripes, x-invariant; bands: aperiodic
        prof = 0.5 * (1 + np.sin(2 * np.pi * np.arange(h) / 8.0))
        total = np.repeat(prof[:, None], w, axis=1)
        b1 = _blur(rng.random(shape), 7, 2)
        b2 = _blur(rng.random(shape), 9, 2)
        b3 = _blur(rng.random(shape), 11, 2)
    elif texture == "flat":
        one = np.ones(shape)
        return one, one, one, one
    else:                            # "rich": aperiodic 2-D structure
        total = 0.6 * _blur(rng.random(shape), 7, 3) + 0.4 * _blur(rng.random(shape), 15, 2)
        b1 = _blur(rng.random(shape), 7, 2)
        b2 = _blur(rng.random(shape), 9, 2)
        b3 = _blur(rng.random(shape), 11, 2)
    return total, b1, b2, b3


def make_pair(shift=(0, 0), shape=(72, 96), D=64, seed=7, texture="rich",
              m_a=0.075, q_a=40.0, m_b=0.0754, q_b=39.9, scale_b=1.0,
              mean_rate=30.0, poisson=True, band_amp=40.0):
    """Two tiles of one physical texture; B's top-left is `shift` (dx, dy)
    relative to A. Different ADC grids per tile. Returns (tile_a, tile_b, shift).
    ``band_amp`` is the per-line rate weight (band windows are the informative
    features; keep it high enough for photon-limited SNR ~0.9 NCC).
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    total, b1, b2, b3 = _textures((h + 2 * PAD, w + 2 * PAD), rng, texture)
    e_a = q_a + m_a * np.arange(D)
    e_b = q_b + m_b * np.arange(D)
    g1_a = np.exp(-((e_a - BAND1_KEV) / 0.35) ** 2)
    g2_a = np.exp(-((e_a - BAND2_KEV) / 0.30) ** 2)
    g3_a = np.exp(-((e_a - HELDOUT_KEV) / 0.35) ** 2)
    g1_b = np.exp(-((e_b - BAND1_KEV) / 0.35) ** 2)
    g2_b = np.exp(-((e_b - BAND2_KEV) / 0.30) ** 2)
    g3_b = np.exp(-((e_b - HELDOUT_KEV) / 0.35) ** 2)
    inband_a = (e_a > BAND1_KEV - 0.5) & (e_a < BAND2_KEV + 0.5)
    inband_b = (e_b > BAND1_KEV - 0.5) & (e_b < BAND2_KEV + 0.5)
    # total structure lives only OUT of band so band windows stay aperiodic;
    # stripes must dominate the total map (wtot) while band windows keep SNR
    wtot_a = np.where(inband_a, 0.0, 30.0)
    wtot_b = np.where(inband_b, 0.0, 30.0)

    def _counts(offset, g1, g2, g3, wtot, scale):
        i, j = offset
        t = total[i:i + h, j:j + w]
        b1c = b1[i:i + h, j:j + w]
        b2c = b2[i:i + h, j:j + w]
        b3c = b3[i:i + h, j:j + w]
        rate = mean_rate * (t[:, :, None] * wtot[None, None, :]
                            + band_amp * b1c[:, :, None] * g1[None, None, :]
                            + band_amp * b2c[:, :, None] * g2[None, None, :]
                            + band_amp * b3c[:, :, None] * g3[None, None, :])
        rate = scale * np.maximum(rate, 0.0)
        if poisson:
            return rng.poisson(rate).astype(np.float64)
        return rate

    dx, dy = shift
    a = _counts((PAD, PAD), g1_a, g2_a, g3_a, wtot_a, 1.0)
    b = _counts((PAD + dy, PAD + dx), g1_b, g2_b, g3_b, wtot_b, scale_b)
    mask = np.ones((h, w), dtype=bool)
    ta = Tile(counts=a, mask=mask.copy(), m=m_a, q=q_a)
    tb = Tile(counts=b, mask=mask.copy(), m=m_b, q=q_b)
    return ta, tb, (int(dx), int(dy))


def _features(tile, windows=WINDOWS + HELDOUT):
    cube, msk = _oriented(tile)
    return tile_features(cube, tile.m, tile.q, windows=windows), msk


def test_recovers_exact_shift_multi_feature():
    ta, tb, gt = make_pair(shift=(-11, 7))
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=32,
                   keys=("total", "41.50keV", "43.00keV"), heldout_keys=("42.25keV",),
                   mask_a=msa, mask_b=msb, cube_a=ta.counts, cube_b=tb.counts)
    assert r.best is not None
    assert r.best["shift_xy"] == list(gt)
    assert r.best["score"] > 0.85
    assert r.baseline is not None and r.baseline["score"] < r.best["score"]
    assert r.best["heldout_score"] is not None and r.best["heldout_score"] > 0.8
    assert r.best["spectral_cosine"] is not None and r.best["spectral_cosine"][0] > 0.95
    assert r.axes["x"]["identifiable"] and r.axes["y"]["identifiable"]


def test_total_only_ambiguous_multi_feature_wins():
    """Striped total (x-invariant, y-periodic) is ambiguous; the aperiodic
    band windows resolve both axes."""
    # weak bands: the total map stays stripe-dominated (x-invariant)
    ta, tb, gt = make_pair(shift=(-9, 6), texture="stripes_y", band_amp=8.0)
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r_tot = match_pair(fa, fb, base_xy=(0, 0), radius=32, keys=("total",),
                       mask_a=msa, mask_b=msb)
    assert r_tot.axes["x"]["identifiable"] is False, r_tot.axes
    assert r_tot.axes["x"]["ridge_width"] >= 20
    # multiple near-maxima (period-8 y copies of the stripe pattern)
    top = max(c["score"] for c in r_tot.candidates)
    assert sum(1 for c in r_tot.candidates if c["score"] >= top - 0.05) >= 2
    r_multi = match_pair(fa, fb, base_xy=(0, 0), radius=32,
                         keys=("total", "41.50keV", "43.00keV"),
                         mask_a=msa, mask_b=msb)
    assert r_multi.best["shift_xy"] == list(gt)
    assert r_multi.axes["x"]["identifiable"] and r_multi.axes["y"]["identifiable"]


def test_mask_excludes_unacquired():
    ta, tb, gt = make_pair(shift=(-8, 5))
    h, w = ta.counts.shape[:2]
    fa, msa = _features(ta)
    fb, _ = _features(tb)
    msk_b = np.ones((h, w), dtype=bool)
    msk_b[: h // 2, : w // 2] = False            # top-left quarter unacquired
    garbage = tb.counts.copy()
    garbage[: h // 2, : w // 2] = 1e7            # junk inside unacquired region
    fb_garbage, _ = _features(replace(tb, counts=garbage))
    r_ok = match_pair(fa, fb, base_xy=(0, 0), radius=32,
                      keys=KEYS3, mask_a=msa, mask_b=msk_b)
    assert r_ok.best["shift_xy"] == list(gt)
    r_bad = match_pair(fa, fb_garbage, base_xy=(0, 0), radius=32,
                       keys=KEYS3, mask_a=msa, mask_b=None)
    assert r_bad.best["shift_xy"] != list(gt), "garbage must corrupt the unmasked score"


def test_low_counts_poisson_robust():
    ta, tb, gt = make_pair(shift=(-6, 10), mean_rate=3.0)
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=32,
                   keys=KEYS3, mask_a=msa, mask_b=msb)
    assert r.best["shift_xy"] == list(gt)


def test_intensity_scale_invariant():
    # NCC is exactly invariant to positive scaling of one tile's counts:
    # scale the SAME Poisson cube (not a re-draw) and scores must match.
    ta, tb, gt = make_pair(shift=(-13, -4))
    _, tb2, _ = make_pair(shift=(-13, -4))     # identical seed -> identical counts
    fa, msa = _features(ta)
    fb, msb = _features(tb2)
    tb_s = replace(tb, counts=tb.counts * 2.5)
    fb_s, _ = _features(tb_s)
    r_s = match_pair(fa, fb_s, base_xy=(0, 0), radius=32, keys=KEYS3, mask_a=msa, mask_b=msb)
    r_u = match_pair(fa, fb, base_xy=(0, 0), radius=32, keys=KEYS3, mask_a=msa, mask_b=msb)
    assert r_s.n_scored > 0 and r_u.n_scored > 0
    assert r_s.best["shift_xy"] == list(gt) == r_u.best["shift_xy"]
    assert abs(r_s.best["score"] - r_u.best["score"]) < 1e-6


def test_x_ridge_flagged_y_identified():
    ta, tb, gt = make_pair(shift=(12, -6), texture="x_flat")
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=32, keys=KEYS3, mask_a=msa, mask_b=msb)
    assert r.axes["x"]["identifiable"] is False
    assert r.axes["x"]["ridge_width"] >= 20
    assert r.axes["y"]["identifiable"] is True
    assert r.best["shift_xy"][1] == gt[1]       # y resolved; x is inside the ridge


def test_axis_peak_shift_matches_best():
    # regression: peak_shift must be the shift value (index - R), not a
    # half-centred index (old formula returned e.g. -23 for a true peak of -14)
    ta, tb, gt = make_pair(shift=(7, -5), seed=11)
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=16, keys=KEYS3,
                   mask_a=msa, mask_b=msb)
    assert r.best is not None
    assert r.axes["x"]["peak_shift"] == gt[0]
    assert r.axes["y"]["peak_shift"] == gt[1]
    # non-zero base: peak_shift is the correction relative to the base
    r2 = match_pair(fa, fb, base_xy=(3, -2), radius=16, keys=KEYS3,
                    mask_a=msa, mask_b=msb)
    assert r2.axes["x"]["peak_shift"] == gt[0] - 3
    assert r2.axes["y"]["peak_shift"] == gt[1] + 2


def test_low_overlap_rejected():
    ta, tb, gt = make_pair(shift=(60, 0), shape=(60, 80))
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(30, 0), radius=32, keys=KEYS3, mask_a=msa, mask_b=msb)
    assert (gt[0] - 30, gt[1]) not in r.scored_shifts, "overlap below min_overlap must be skipped"
    assert r.n_scored < 65 * 65
    assert r.baseline is not None               # (0,0) relative = shift (30,0): full 4800 px


def test_flat_overlap_invalid():
    ta, tb, _ = make_pair(shift=(4, 2), texture="flat", poisson=False)
    fa, msa = _features(ta)
    fb, msb = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=16, keys=KEYS3, mask_a=msa, mask_b=msb)
    assert r.best is None and r.n_scored == 0


def test_auto_windows_deterministic_and_in_range():
    ta, tb, _ = make_pair()
    w1 = choose_feature_windows([ta, tb])
    w2 = choose_feature_windows([ta, tb])
    assert w1 == w2
    assert len(w1) == 3
    assert all(39.9 < c < 44.8 for c in w1)
    assert w1 == tuple(sorted(w1))
    assert min(abs(c - BAND1_KEV) for c in w1) <= 0.2
    assert min(abs(c - BAND2_KEV) for c in w1) <= 0.2


def test_spectral_cosine_high_for_same_texture():
    ta, tb, gt = make_pair(shift=(3, -8))
    fa, _ = _features(ta)
    fb, _ = _features(tb)
    r = match_pair(fa, fb, base_xy=(0, 0), radius=16,
                   keys=KEYS3,
                   cube_a=ta.counts, cube_b=tb.counts)
    assert r.best["shift_xy"] == list(gt)
    assert r.best["spectral_cosine"][0] > 0.95


# ---- real reference pair (local, gitignored) ---------------------------------
# m/q from the OME mosaic provenance (see audit/audit_20261202/package/
# PHASE2_REGISTRATION_BENCHMARK.md); both tiles oriented rot90=2.
_M1, _Q1 = 0.07537362637362638, 0.5263076923076921
_M2, _Q2 = 0.0753736, 0.526308


def _real_tile(path, m, q):
    counts = np.load(path)["img"].astype(np.float64)
    return Tile(counts=counts, mask=np.ones(counts.shape[:2], dtype=bool), m=m, q=q, rot90=2)


@requires_real_data
def test_real_pair_reproduces_benchmark():
    ta = _real_tile(AREA1, _M1, _Q1)
    tb = _real_tile(AREA2, _M2, _Q2)
    fa, msa = _features(ta, windows=(10.48, 12.51, 3.69, 6.41))
    fb, msb = _features(tb, windows=(10.48, 12.51, 3.69, 6.41))
    r = match_pair(fa, fb, base_xy=(-123, 5), radius=32,
                   keys=("total", "10.48keV", "12.51keV"),
                   heldout_keys=("3.69keV", "6.41keV"),
                   mask_a=msa, mask_b=msb, cube_a=ta.counts, cube_b=tb.counts)
    assert r.best is not None
    assert r.best["shift_xy"] == [-24, -14]
    assert abs(r.best["score"] - 0.9244) < 0.005
    assert abs(r.baseline["score"] - 0.4126) < 0.005
    assert abs(r.best["heldout_score"] - 0.9745) < 0.005
    assert r.best["spectral_cosine"][0] > 0.6   # strongly correlated, not a probability
    assert r.n_scored == 4152
    assert r.axes["x"]["identifiable"] is False
    assert r.axes["x"]["ridge_width"] >= 40
    assert r.axes["y"]["identifiable"] is True


# ---------------------------------------------------------------------------
# M2: graph solve (robust weighted positions from pair constraints)
# ---------------------------------------------------------------------------

# A consistent 4-tile graph (anchor 0): p1-p0=(100,0), p2-p1=(100,-15),
# p3-p2=(-80,125), p3-p0=(120,110). Targets: p1=(100,0) p2=(200,-15) p3=(120,110).
def _cycle_constraints():
    return [Constraint(0, 1, 100, 0, 0.95), Constraint(1, 2, 100, -15, 0.90),
            Constraint(2, 3, -80, 125, 0.92), Constraint(0, 3, 120, 110, 0.97)]

_CYCLE_START = {0: (0, 0), 1: (103, 8), 2: (196, -9), 3: (117, 118)}
_CYCLE_TARGET = {0: (0, 0), 1: (100, 0), 2: (200, -15), 3: (120, 110)}


def test_graph_exact_recovery_consistent_cycle():
    p = solve_positions(dict(_CYCLE_START), _cycle_constraints(),
                        anchor=0, radius=32)
    assert p.proposed_positions == _CYCLE_TARGET       # integer, exact
    assert p.anchor == 0 and p.scope == "all"
    assert all(isinstance(v, int) for pt in p.proposed_positions.values() for v in pt)
    assert not p.rejected_edges and len(p.accepted_edges) == 4
    assert p.diagnostics["disconnected_nodes"] == []


def test_graph_rejects_outlier_edge():
    cons = _cycle_constraints() + [Constraint(0, 1, 140, 0, 0.50)]
    p = solve_positions(dict(_CYCLE_START), cons, anchor=0, radius=32)
    assert p.proposed_positions == _CYCLE_TARGET       # outlier must not warp the solve
    assert len(p.rejected_edges) == 1
    rej = p.rejected_edges[0]
    assert {rej["i"], rej["j"]} == {0, 1}
    assert rej["residual_px"] > 6.0


def test_graph_disconnected_component_untouched():
    start = {0: (0, 0), 1: (54, -3), 2: (500, 500)}
    p = solve_positions(start, [Constraint(0, 1, 50, 0, 0.9)], anchor=0, radius=32)
    assert p.proposed_positions[1] == (50, 0)
    assert p.proposed_positions[2] == (500, 500)      # no anchor -> untouched
    assert p.diagnostics["disconnected_nodes"] == [2]
    assert p.per_tile_quality[2]["moved"] is False


def test_graph_selected_mode_only_selected_moves():
    start = {0: (0, 0), 1: (103, 8), 2: (196, -9)}
    p = solve_positions(start, [Constraint(0, 1, 100, 0, 0.95)],
                        anchor=0, radius=32, scope="selected", selected=1)
    assert p.proposed_positions[1] == (100, 0)        # pulled to target
    for i in (0, 2):
        assert p.proposed_positions[i] == start[i]    # frozen
    assert p.diagnostics["free_nodes"] == (1,)


def test_graph_constraint_with_fixed_j_end():
    # p_j = p_i + (dx, dy) with j the anchor (fixed): i must move to p_j - d.
    start = {0: (0, 0), 1: (103, 8)}
    p = solve_positions(start, [Constraint(1, 0, -100, 0, 0.95)],
                        anchor=0, radius=32)
    assert p.proposed_positions[0] == (0, 0)          # anchor frozen
    assert p.proposed_positions[1] == (100, 0)        # p_i = p_j - (-100, 0)
    assert not p.rejected_edges


def test_graph_radius_bound_verified_after_solve():
    start = {0: (0, 0), 1: (0, 0)}
    p = solve_positions(start, [Constraint(0, 1, 50, 0, 1.0)], anchor=0, radius=32)
    assert p.proposed_positions[1] == (0, 0)          # 50px > 32px: rejected, no move
    q = p.per_tile_quality[1]
    assert q["in_range"] is False and q["moved"] is False
    assert "radius" in q["reason"]


def test_graph_unidentifiable_axis_not_moved():
    start = {0: (0, 0), 1: (60, 10)}
    cons = [Constraint(0, 1, 50, 20, 1.0, identifiable_x=False)]
    p = solve_positions(start, cons, anchor=0, radius=32)
    assert p.proposed_positions[1] == (60, 20)        # y moved, x untouched
    assert p.per_tile_quality[1]["dx"] == 0
    assert p.accepted_edges and p.accepted_edges[0]["residual_px"] < 1.0


def test_graph_pure_no_mutation():
    start = {0: (0, 0), 1: (103, 8)}
    snapshot = dict(start)
    cons = [Constraint(0, 1, 100, 0, 0.95)]
    p = solve_positions(start, cons, anchor=0, radius=32)
    assert start == snapshot                          # input never mutated
    assert p.proposed_positions is not start          # proposal is a fresh container
    assert p.initial_positions == snapshot