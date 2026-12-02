#!/usr/bin/env python3
"""Phase II M4 benchmark — production registration (registration.py).

Measures, no ground truth on real data:
  1. synthetic exact-recovery grid: 8 orientations x 3 intensity scales x
     2 masks x {total-only, multi-channel} production match_pair,
     spectral-cosine finalist separation (multi-channel);
  2. graph solve: consistent grid w/ outlier + disconnected tile,
     contradictory loop, solve timing vs N;
  3. real pair (test_data/ragazzo_triste): cold/warm feature + match time,
     ridge identifiability, top candidates, sha256 vs provenance, peak RSS.
All numbers land in out/bench_results.json (+PNG landscape for the real pair).
"""
from __future__ import annotations
import argparse, hashlib, json, platform, resource, subprocess, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from xrf_mosaic.processing.registration import (  # noqa: E402
    DEFAULT_RIDGE_TOL, match_pair, solve_positions, spectral_cosine,
    tile_features, Constraint,
)
from xrf_mosaic.processing.mosaic import Tile  # noqa: E402

DATA = REPO / 'test_data' / 'ragazzo_triste'
AREA_A = 'Ragazzo-triste_area1_altosx_38-90_calibrated.npz'
AREA_B = 'Ragazzo-triste_area2_tris_altodx_38-90_calibrated.npz'
MOSAIC = 'mosaic_ragazzo_triste.ome.tif'
RADIUS = 32
OUT = Path(__file__).resolve().parent / 'out'


def ome_metadata(path: Path) -> dict:
    with tifffile.TiffFile(path) as f:
        root = ET.fromstring(f.ome_metadata)
    for elem in root.iter():
        if elem.tag.endswith('M') and elem.attrib.get('K') == 'meta':
            return json.loads(elem.text)
    raise ValueError('xrfraw OME MapAnnotation meta not found')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def orient(cube: np.ndarray, tr: dict) -> np.ndarray:
    out = np.rot90(cube, int(tr['rot90']), axes=(0, 1))
    if tr.get('flip_x'):
        out = np.flip(out, axis=1)
    if tr.get('flip_y'):
        out = np.flip(out, axis=0)
    return out


def inv_orient(data: np.ndarray, tr: dict) -> np.ndarray:
    """Inverse of orient: both tiles capture the SAME scene; tile B's raw
    scanner frame needed rot90/flips to line up with A's frame."""
    out = data
    if tr.get('flip_y'):
        out = np.flip(out, axis=0)
    if tr.get('flip_x'):
        out = np.flip(out, axis=1)
    return np.rot90(out, 4 - int(tr['rot90']), axes=(0, 1))


# ---------------------------------------------------------------------------
# 1. synthetic exact-recovery grid (production tile_features + match_pair)
# ---------------------------------------------------------------------------
def _scene3d(y0: int, y1: int, x0: int, x1: int, D: int, m: float, q: float) -> np.ndarray:
    """Infinite scene as EXPECTED COUNTS (y1-y0, x1-x0, D).

    Two ingredients, both in absolute scene coordinates:
      * brightness texture: the 4-term axis-aligned incommensurate pattern
        (M3 design: unique 1.0 NCC peak, runner-up 0.965, per-axis ridge 3);
      * spectral composition f(y,x) in [0,1]: a slow spatial blend between
        two 'materials' (gaussian channel profiles at 31.2 / 33.8 keV) over a
        shared background — so per-pixel spectra vary in space and the
        spectral-cosine diagnostic is not degenerate (with a uniform channel
        profile every pixel has the same shape and the cosine is ~1 at every
        shift, carrying no information).
    Tiles are CROPS of this scene."""
    Y, X = np.mgrid[y0:y1, x0:x1]
    b = (50.0 + 15.0 * np.sin(2 * np.pi * X / 12.7)
           + 6.0 * np.sin(2 * np.pi * X / 8.9 + 0.9)
           + 12.0 * np.cos(2 * np.pi * Y / 11.3)
           + 5.0 * np.cos(2 * np.pi * Y / 6.4 + 1.3))
    f = 0.5 + 0.5 * np.sin(2 * np.pi * Y / 13.7 + 0.5) * np.cos(2 * np.pi * X / 19.3)
    E = q + m * np.arange(D)
    g1 = np.exp(-((E - 31.2) ** 2) / (2 * 0.35 ** 2))   # material 1 profile
    g2 = np.exp(-((E - 33.8) ** 2) / (2 * 0.45 ** 2))   # material 2 profile
    mix = 0.1 + 3.0 * (1.0 - f)[..., None] * g1[None, None, :] \
        + 3.0 * f[..., None] * g2[None, None, :]
    return (b[..., None] * mix).astype(np.float64)


def synth_grid(out: dict, *, seed: int = 20261202) -> None:
    H, W, D, M, Q = 120, 90, 100, 0.05, 30.0   # E[k] = M*k + Q -> 30..35 keV
    truth = (7, -5)              # B top-left vs A, in A pixel coords (col,row)
    scene = _scene3d(-80, 200, -80, 180, D, M, Q)
    a_exp = scene[80:200, 80:170]                               # A's crop of the scene
    b_exp = scene[75:195, 87:177]                               # B's crop (top-left at truth)
    manual = (truth[0] + 12, truth[1] - 9)   # ~15 px manual error
    expected = (truth[0] - manual[0], truth[1] - manual[1])  # correction
    win_multi = (31.0, 32.5, 34.0)
    rows = []
    t_match = 0.0
    for rot in range(4):
        for fx in (False, True):
            for fy in (False, True):
                tr = {'rot90': rot, 'flip_x': fx, 'flip_y': fy}
                b_raw = inv_orient(b_exp, tr)
                assert orient(b_raw, tr).shape == b_exp.shape
                for scale_b in (0.5, 1.0, 2.0):
                    for hole in (False, True):
                        for feats in ('total', 'multi'):
                            rng = np.random.default_rng(seed + rot * 97 + (fx << 2) + (fy << 1) + hole)
                            a = rng.poisson(a_exp).astype(np.float32)
                            b = rng.poisson(orient(b_raw, tr) * scale_b).astype(np.float32)
                            if hole:
                                b[40:50, 20:40] = 0.0
                            ma = (a.sum(axis=2) > 0)
                            mb = (b.sum(axis=2) > 0)
                            windows = () if feats == 'total' else win_multi
                            fa = tile_features(a, M, Q, windows=windows, half_width=0.20)
                            fb = tile_features(b, M, Q, windows=windows, half_width=0.20)
                            t0 = time.perf_counter()
                            pm = match_pair(fa, fb, manual, radius=RADIUS,
                                            mask_a=ma, mask_b=mb,
                                            cube_a=a, cube_b=b)
                            t_match += time.perf_counter() - t0
                            best = pm.best or {}
                            got = tuple(best.get('shift_xy', ()))
                            ok = got == expected
                            if feats == 'multi' and best is not None:
                                from xrf_mosaic.processing.registration import _overlap_slices
                                dx, dy = manual[0] + got[0], manual[1] + got[1]
                                ov = _overlap_slices(a.shape[:2], b.shape[:2], dx, dy)
                                cos_true = (spectral_cosine(a, b, ov[0], ov[1], ov[2], ov[3])
                                            if ov else None)
                                ov0 = _overlap_slices(a.shape[:2], b.shape[:2], *manual)
                                cos_manual = (spectral_cosine(a, b, ov0[0], ov0[1], ov0[2], ov0[3])
                                              if ov0 else None)
                            else:
                                cos_true = cos_manual = None
                            rows.append({
                                'rot90': rot, 'flip_x': fx, 'flip_y': fy,
                                'scale_b': scale_b, 'hole': hole, 'features': feats,
                                'expected': list(expected), 'best': list(got), 'ok': ok,
                                'score': round(float(best.get('score', float('nan'))), 4),
                                'n_scored': pm.n_scored,
                                'ridge': {ax: pm.axes[ax]['ridge_width'] for ax in 'xy'},
                                'identifiable': {ax: pm.axes[ax]['identifiable'] for ax in 'xy'},
                                'spectral_at_best': None if cos_true is None else round(float(cos_true[0]), 4),
                                'spectral_at_manual': None if cos_manual is None else round(float(cos_manual[0]), 4),
                            })
    n = len(rows)
    out['synthetic'] = {
        'design': {'shape': [H, W, D], 'm_q': [M, Q], 'truth_xy': list(truth),
                    'manual_xy': list(manual), 'expected_correction': list(expected),
                    'radius': RADIUS, 'windows': list(win_multi),
                    'noise': ('Poisson realization of per-pixel expected counts; '
                              'scene = 4-term brightness texture x spatial blend of two '
                              'material profiles (31.2/33.8 keV) over background; '
                              'scale_b in {0.5,1,2}')},
        'n_configs': n,
        'match_time_s_total': round(t_match, 2),
        'match_time_ms_per_call_mean': round(1000 * t_match / n, 2),
        'by_features': {},
        'rows': rows,
    }
    for feats in ('total', 'multi'):
        sub = [r for r in rows if r['features'] == feats]
        out['synthetic']['by_features'][feats] = {
            'n': len(sub),
            'exact_recovery': f"{sum(r['ok'] for r in sub)}/{len(sub)}",
            'mean_score_at_truth': round(float(np.mean([r['score'] for r in sub])), 4),
            'spectral_sep_best_minus_manual': (None if all(r['spectral_at_best'] is None for r in sub)
                                                else round(float(np.mean([
                                                    r['spectral_at_best'] - r['spectral_at_manual']
                                                    for r in sub
                                                    if r['spectral_at_best'] is not None and r['spectral_at_manual'] is not None
                                                ])), 4)),
        }


# ---------------------------------------------------------------------------
# 2. graph solve (production solve_positions)
# ---------------------------------------------------------------------------
def graph_solve(out: dict) -> None:
    # 2x4 grid + one disconnected tile; edges = exact truth differences;
    # start positions carry a (2,-1) manual offset.
    def _grid_truth():
        truth = {}
        for r in range(2):
            for c in range(4):
                i = r * 4 + c
                truth[i] = (c * 90 + (1 if i % 2 else -1), r * 90 + (1 if i % 3 else 0))
        truth[8] = (400, 400)
        return truth

    def _grid_cons(truth):
        cons = []
        for i in range(8):
            r, c = divmod(i, 4)
            if c < 3:
                cons.append(Constraint(i, i + 1, truth[i + 1][0] - truth[i][0],
                                       truth[i + 1][1] - truth[i][1], weight=0.6))
            if r == 0:
                cons.append(Constraint(i, i + 4, truth[i + 4][0] - truth[i][0],
                                       truth[i + 4][1] - truth[i][1], weight=0.8))
        return cons

    truth = _grid_truth()
    pos = {i: (x + 2, y - 1) for i, (x, y) in truth.items()}

    # 1) consistent graph: anchor fixed, others land exactly on their manual
    #    start (edges encode the truth differences; the anchor offset is kept).
    cons = _grid_cons(truth)
    t0 = time.perf_counter()
    pr = solve_positions(pos, cons, anchor=0, radius=32, scope='all')
    dt_grid = time.perf_counter() - t0
    dev = {i: (abs(pr.proposed_positions[i][0] - pos[i][0]) +
               abs(pr.proposed_positions[i][1] - pos[i][1])) for i in range(9)}
    out['graph_grid_consistent'] = {
        'n_tiles': 8, 'n_edges': len(cons),
        'anchor_fixed': pr.proposed_positions[0] == pos[0],
        'disconnected_untouched': pr.proposed_positions[8] == pos[8],
        'exact_recovery': all(v == 0 for v in dev.values()),
        'max_deviation_from_start_px': max(dev.values()),
        'n_accepted': len(pr.accepted_edges), 'n_rejected': len(pr.rejected_edges),
        'solve_time_ms': round(dt_grid * 1000, 3),
    }
    # 2) gross outlier (one edge 50 px off, low weight): the documented M2
    #    contract — outlier rejected, consistent tiles exact.
    cons2 = cons + [Constraint(1, 2, truth[2][0] - truth[1][0] + 50, 0.0, weight=0.5)]
    t0 = time.perf_counter()
    pr2 = solve_positions(pos, cons2, anchor=0, radius=32, scope='all')
    dt_grid2 = time.perf_counter() - t0
    dev2 = {i: (abs(pr2.proposed_positions[i][0] - pos[i][0]) +
                abs(pr2.proposed_positions[i][1] - pos[i][1])) for i in range(8)}
    out['graph_grid_outlier'] = {
        'outlier_edge': [1, 2], 'outlier_offset_px': 50,
        'outlier_rejected': any(e['i'] == 1 and e['j'] == 2 for e in pr2.rejected_edges),
        'outlier_residual_px': next((e['residual_px'] for e in pr2.rejected_edges
                                     if {e['i'], e['j']} == {1, 2}), None),
        'exact_recovery': all(v == 0 for v in dev2.values()),
        'max_deviation_from_start_px': max(dev2.values()),
        'n_accepted': len(pr2.accepted_edges), 'n_rejected': len(pr2.rejected_edges),
        'solve_time_ms': round(dt_grid2 * 1000, 3),
    }
    # 3) distributed loop inconsistency: 4-cycle, 3 consistent edges, 1 edge
    #    20 px off. Known behaviour: the per-edge residual gate only rejects
    #    GROSS single-edge outliers; a loop error is spread over the cycle
    #    (each edge ~5 px, under the 6 px gate) — reported, not rejected.
    lp = {0: (0, 0), 1: (90, 0), 2: (90, 90), 3: (0, 90)}
    lcons = [Constraint(0, 1, 90, 0), Constraint(1, 2, 0, 90),
             Constraint(3, 0, 0, -90), Constraint(2, 3, -70, 0)]  # last off by 20
    t0 = time.perf_counter()
    lpr = solve_positions(lp, lcons, anchor=0, radius=32, scope='all')
    dt_loop = time.perf_counter() - t0
    out['graph_loop_distributed'] = {
        'loop_error_px': 20, 'n_rejected': len(lpr.rejected_edges),
        'max_displacement_from_manual_px': max(abs(v[0] - u[0]) + abs(v[1] - u[1])
                                               for u, v in zip(lp.values(),
                                                               lpr.proposed_positions.values())),
        'note': 'loop closure error is distributed over the cycle, not rejected; '
                'per-edge gate targets gross single-edge outliers',
        'solve_time_ms': round(dt_loop * 1000, 3),
    }
    # solve timing vs N (chain graph).
    times = {}
    for N in (2, 4, 8, 16):
        p = {i: (i * 90, 0) for i in range(N)}
        c = [Constraint(i, i + 1, 90, 0) for i in range(N - 1)]
        best = float('inf')
        for _ in range(11):
            t0 = time.perf_counter()
            solve_positions(p, c, anchor=0, radius=32)
            best = min(best, time.perf_counter() - t0)
        times[str(N)] = round(best * 1e6, 1)  # best of 11, µs
    out['graph_timing_us_best_of_11'] = times


# ---------------------------------------------------------------------------
# 3. real pair (test_data/ragazzo_triste) — production path
# ---------------------------------------------------------------------------
def real_pair(out: dict) -> None:
    meta = ome_metadata(DATA / MOSAIC)
    inputs = meta['provenance']['inputs']
    # map area files to provenance inputs by hash
    info = {}
    for name in (AREA_A, AREA_B):
        h = sha256(DATA / name)
        match = next((i for i in inputs if i.get('sha256') == h), None)
        info[name] = match
    out['real_pair'] = {'mosaic': str(DATA / MOSAIC)}
    if None in info.values():
        out['real_pair']['error'] = 'tile sha256 not found in mosaic provenance'
        return
    t0 = time.perf_counter()
    with np.load(DATA / AREA_A) as z:
        a0 = z['img']
    with np.load(DATA / AREA_B) as z:
        b0 = z['img']
    read_s = time.perf_counter() - t0
    tr_a, tr_b = info[AREA_A]['transform'], info[AREA_B]['transform']
    a = orient(a0, tr_a)
    b = orient(b0, tr_b)
    base = (int(tr_b['x'] - tr_a['x']), int(tr_b['y'] - tr_a['y']))
    tiles = [Tile(a0, a0.sum(axis=2) > 0, float(info[AREA_A]['applied_m']), float(info[AREA_A]['applied_q']),
                  rot90=int(tr_a['rot90']), flip_x=bool(tr_a.get('flip_x')), flip_y=bool(tr_a.get('flip_y'))),
             Tile(b0, b0.sum(axis=2) > 0, float(info[AREA_B]['applied_m']), float(info[AREA_B]['applied_q']),
                  rot90=int(tr_b['rot90']), flip_x=bool(tr_b.get('flip_x')), flip_y=bool(tr_b.get('flip_y')))]
    from xrf_mosaic.processing.registration import choose_feature_windows
    windows = choose_feature_windows(tiles)
    ma, mb = a.sum(axis=2) > 0, b.sum(axis=2) > 0
    results = {}
    for label, windows_ in (('total_only', ()), ('multi', windows)):
        t0 = time.perf_counter()
        fa = tile_features(a, tiles[0].m, tiles[0].q, windows=windows_, half_width=0.20)
        fb = tile_features(b, tiles[1].m, tiles[1].q, windows=windows_, half_width=0.20)
        cold_feat_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pm = match_pair(fa, fb, base, radius=RADIUS, mask_a=ma, mask_b=mb,
                        cube_a=a, cube_b=b)
        cold_match_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pm2 = match_pair(fa, fb, base, radius=RADIUS, mask_a=ma, mask_b=mb,
                         cube_a=a, cube_b=b)
        warm_match_s = time.perf_counter() - t0
        best = pm.best or {}
        cand = []
        for c in pm.candidates[:3]:
            ov = None
            from xrf_mosaic.processing.registration import _overlap_slices
            ov = _overlap_slices(a.shape[:2], b.shape[:2],
                                 base[0] + c['shift_xy'][0], base[1] + c['shift_xy'][1])
            sc = None
            if ov:
                s = spectral_cosine(a, b, ov[0], ov[1], ov[2], ov[3])
                sc = round(float(s[0]), 4) if s else None
            cand.append({'shift_xy': list(c['shift_xy']), 'score': round(float(c['score']), 4),
                         'spectral_cosine': sc})
        results[label] = {
            'windows_keV': [round(w, 3) for w in windows_],
            'n_scored': pm.n_scored,
            'cold_feature_ms': round(cold_feat_s * 1000, 1),
            'cold_match_ms': round(cold_match_s * 1000, 1),
            'warm_match_ms': round(warm_match_s * 1000, 1),
            'best_shift': list(best.get('shift_xy', ())),
            'best_score': round(float(best.get('score', float('nan'))), 4),
            'baseline_score': None if pm.baseline is None else round(float(pm.baseline['score']), 4),
            'axes': {ax: dict(pm.axes[ax]) for ax in 'xy'},
            'top_candidates': cand,
        }
    out['real_pair'].update({
        'shapes': {'A_oriented': list(a.shape), 'B_oriented': list(b.shape)},
        'sha256_match_provenance': [info[AREA_A] is not None, info[AREA_B] is not None],
        'base_xy': list(base), 'read_s': round(read_s, 3),
        'ridges': {ax: results['multi']['axes'][ax]['ridge_width'] for ax in 'xy'},
        'identifiable': {ax: results['multi']['axes'][ax]['identifiable'] for ax in 'xy'},
        'claim': 'NO ground truth supplied; no unambiguous exact x shift claimed '
                 '(per Phase I finding: x ridge is wide, y better identifiable).',
        **{k: v for k, v in results.items()},
    })
    # landscape figure (pure-stdlib PNG writer; no matplotlib in the venv)
    keys = [k for k in fa.maps.keys()]
    real_pair_figure(fa, fb, base, RADIUS, ma, mb, keys, pm)
    out['real_pair']['figure'] = 'real_pair_landscape.png'


def suite_status(out: dict) -> None:
    r = subprocess.run([str(REPO / '.venv/bin/python'), '-m', 'pytest', 'tests/', '-q', '--no-header', '-p', 'no:cacheprovider'],
                       cwd=REPO, capture_output=True, text=True, timeout=1200)
    last = [l for l in r.stdout.strip().splitlines() if l.strip()][-1:]
    out['test_suite'] = {'summary': last[0] if last else r.stdout[-200:], 'exit_code': r.returncode}


# ---------------------------------------------------------------------------
# Self-contained PNG rendering (no matplotlib in the project venv).
def _write_png(path, rgb: np.ndarray) -> None:
    import struct, zlib
    h, w, _ = rgb.shape
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))
    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 9))
    png += chunk(b'IEND', b'')
    path.write_bytes(png)


_FONT5x7 = {
    '0': '01110 10001 10011 10101 11001 10001 01110', '1': '00100 01100 00100 00100 00100 00100 01110',
    '2': '01110 10001 00001 00110 01000 10000 11111', '3': '01110 10001 00001 00110 00001 10001 01110',
    '4': '00010 00110 01010 10010 11111 00010 00010', '5': '11111 10000 11110 00001 00001 10001 01110',
    '6': '00110 01000 10000 11110 10001 10001 01110', '7': '11111 00001 00010 00100 01000 01000 01000',
    '8': '01110 10001 10001 01110 10001 10001 01110', '9': '01110 10001 10001 01111 00001 00010 01100',
    'a': '00000 00000 01110 00001 01110 10001 01110', 'b': '11100 10010 10000 10100 10010 10010 11100',
    'c': '00000 00000 01110 10000 10000 10001 01110', 'd': '00000 00001 00001 01101 10011 10001 01111',
    'e': '00000 00000 11110 10000 11110 10000 01110', 'f': '00111 01000 01000 11100 01000 01000 01000',
    'g': '00000 01111 10001 10001 01110 00001 01110', 'h': '10000 10000 10100 11000 10100 10001 10001',
    'i': '00100 00000 01100 00100 00100 00100 01110', 'j': '00010 00000 00110 00010 00010 10010 01100',
    'k': '10000 10000 10100 11000 10100 10010 10001', 'l': '01100 00100 00100 00100 00100 00100 01110',
    'm': '00000 00000 11010 10101 10101 10101 10101', 'n': '00000 00000 10100 10010 10001 10001 10001',
    'o': '00000 00000 01110 10001 10001 10001 01110', 'p': '00000 00000 11110 10001 11110 10000 10000',
    'q': '00000 00000 10110 10001 10001 10110 00001', 'r': '00000 00000 10110 10001 10100 10000 10000',
    's': '00000 00000 01111 10000 01110 00001 11110', 't': '01000 01000 11100 01000 01000 01001 00110',
    'u': '00000 00000 10001 10001 10001 10011 01101', 'v': '00000 00000 10001 10001 10001 01010 00100',
    'w': '00000 00000 10001 10101 10101 10101 01010', 'x': '00000 00000 10001 01010 00100 01010 10001',
    'y': '00000 00000 10001 10001 01110 00001 01110', 'z': '00000 00000 11111 00010 00100 01000 11111',
    ' ': '00000 00000 00000 00000 00000 00000 00000', '-': '00000 00000 00000 11111 00000 00000 00000',
    '#': '01010 01010 11111 01010 11111 01010 01010', '(': '00010 00100 01000 01000 01000 00100 00010',
    ')': '01000 00100 00010 00010 00010 00100 01000', ',': '00000 00000 00000 00000 00110 00100 01000',
    '.': '00000 00000 00000 00000 00000 00110 00110', '/': '00001 00010 00100 00100 01000 10000 10000',
    ':': '00000 00110 00110 00000 00110 00110 00000',
}


def _text(rgb: np.ndarray, x: int, y: int, s: str, scale: int = 2,
          color=(40, 40, 40)) -> int:
    cx = x
    for ch in s.lower():
        g = _FONT5x7.get(ch, _FONT5x7[' '])
        rows = [int(r, 2) for r in g.split()]
        for ry in range(7):
            for rx in range(5):
                if (rows[ry] >> (4 - rx)) & 1:
                    rgb[y + ry * scale:y + (ry + 1) * scale,
                        cx + rx * scale:cx + (rx + 1) * scale] = color
        cx += 6 * scale
    return cx


_CMAP = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]


def _cmap(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0) * (len(_CMAP) - 1)
    i = int(t)
    if i >= len(_CMAP) - 1:
        return _CMAP[-1]
    f = t - i
    a, b = _CMAP[i], _CMAP[i + 1]
    return tuple(int(a[k] + (b[k] - a[k]) * f) for k in range(3))  # type: ignore[return-value]


def _landscape_matrix(fa, fb, base, radius, mask_a, mask_b, keys) -> np.ndarray:
    """Rebuild the match_pair score matrix with the same primitives
    (private helpers, exact formula) — used only for the figure."""
    from xrf_mosaic.processing.registration import (_overlap_slices, _masked_ncc,
                                                     DEFAULT_MIN_OVERLAP)
    shape_a = next(iter(fa.maps.values())).shape
    shape_b = next(iter(fb.maps.values())).shape
    fa64 = {k: fa.maps[k].astype(np.float64) for k in keys}
    fb64 = {k: fb.maps[k].astype(np.float64) for k in keys}
    matrix = np.full((2 * radius + 1, 2 * radius + 1), np.nan)
    for sy in range(-radius, radius + 1):
        for sx in range(-radius, radius + 1):
            ov = _overlap_slices(shape_a, shape_b, base[0] + sx, base[1] + sy)
            if ov is None:
                continue
            ya, xa, yb, xb, n = ov
            valid = None
            if mask_a is not None or mask_b is not None:
                valid = np.ones((ya.stop - ya.start, xa.stop - xa.start), dtype=bool)
                if mask_a is not None:
                    valid &= mask_a[ya, xa]
                if mask_b is not None:
                    valid &= mask_b[yb, xb]
                n = int(valid.sum())
            if n < DEFAULT_MIN_OVERLAP:
                continue
            vals = [_masked_ncc(fa64[k][ya, xa], fb64[k][yb, xb], valid) for k in keys]
            if any(v is None for v in vals):
                continue
            matrix[sy + radius, sx + radius] = float(np.mean(vals))
    return matrix


def real_pair_figure(fa, fb, base, radius, mask_a, mask_b, keys, pm) -> None:
    W, H = 1600, 640
    fig = np.full((H, W, 3), 255, dtype=np.uint8)
    _text(fig, 20, 18, 'real pair registration landscape (multi feature, radius '
           f'{radius})', 3)
    matrix = _landscape_matrix(fa, fb, base, radius, mask_a, mask_b, keys)
    finite = matrix[np.isfinite(matrix)]
    lo, hi = float(finite.min()), float(finite.max())
    # panel 1: heatmap (left)
    x0, y0, size = 60, 110, 440
    cell = size // (2 * radius + 1)
    for iy in range(2 * radius + 1):
        for ix in range(2 * radius + 1):
            v = matrix[iy, ix]
            if not np.isfinite(v):
                continue
            c = _cmap((v - lo) / (hi - lo) if hi > lo else 0.5)
            fig[y0 + iy * cell:y0 + (iy + 1) * cell, x0 + ix * cell:x0 + (ix + 1) * cell] = c
    _text(fig, x0, y0 - 30, 'score landscape (B shift vs A)', 2)
    # markers: manual (blue) at (0,0), best (red)
    def mark(sx, sy, color):
        cx = x0 + (sx + radius) * cell + cell // 2
        cy = y0 + (sy + radius) * cell + cell // 2
        fig[cy - 10:cy + 10, cx - 2:cx + 2] = color
        fig[cy - 2:cy + 2, cx - 10:cx + 10] = color
    mark(0, 0, (20, 80, 220))
    if pm.best is not None:
        mark(int(pm.best['shift_xy'][0]), int(pm.best['shift_xy'][1]), (220, 30, 30))
    _text(fig, x0, y0 + size + 12, 'blue: manual base   red: best', 2)
    _text(fig, x0, y0 + size + 34, f'score range {lo:.3f} .. {hi:.3f}', 2)
    # panel 2: ridge profiles (middle)
    x1 = 620
    _text(fig, x1, 80, 'ridge profiles (row/col through best)', 2)
    bx = int(pm.best['shift_xy'][0]) if pm.best else 0
    by = int(pm.best['shift_xy'][1]) if pm.best else 0
    prof_x = np.nan_to_num(matrix[by + radius], nan=lo)
    prof_y = np.nan_to_num(matrix[:, bx + radius], nan=lo)
    def polyline(xp, yp, wpx, color):
        n = len(yp)
        xs = xp + np.linspace(0, wpx, n).astype(int)
        for i in range(n - 1):
            fig[yp[i]:yp[i] + 1, xs[i]:xs[i + 1] + 1] = color
            fig[yp[i] + 1:yp[i + 1] + 1, xs[i + 1]:xs[i + 1] + 1] = color
    def scale_profile(p, ytop, h):
        lo2, hi2 = float(np.nanmin(p)), float(np.nanmax(p))
        if hi2 <= lo2:
            hi2 = lo2 + 1e-9
        return (ytop + h - (p - lo2) / (hi2 - lo2) * (h - 20) - 10).astype(int)
    wpx = 420
    py_x = scale_profile(prof_x, 120, 180)
    polyline(np.arange(len(prof_x)) + x1, py_x, wpx, (220, 30, 30))
    _text(fig, x1 + wpx + 10, 180, 'x', 3, color=(220, 30, 30))
    py_y = scale_profile(prof_y, 360, 180)
    polyline(np.arange(len(prof_y)) + x1, py_y, wpx, (30, 130, 30))
    _text(fig, x1 + wpx + 10, 420, 'y', 3, color=(30, 130, 30))
    for ax, lab in (('x', 'x ridge'), ('y', 'y ridge')):
        info = pm.axes[ax]
        _text(fig, x1, (308 if ax == 'x' else 548),
              f"{lab}: width {info['ridge_width']} px -> "
              f"{'identifiable' if info['identifiable'] else 'NOT identifiable'}", 2)
    # panel 3: top candidates (right)
    x2 = 1180
    _text(fig, x2, 80, 'top candidates (spatially distinct)', 2)
    yy = 130
    for i, c in enumerate(list(pm.candidates)[:6]):
        wbar = int(max(0, min(1.0, c['score'])) * 380)
        _text(fig, x2, yy, f"#{i + 1} ({c['shift_xy'][0]},{c['shift_xy'][1]}) "
               f"{c['score']:.3f}", 2)
        fig[yy + 20:yy + 32, x2:x2 + 380] = (225, 225, 225)
        fig[yy + 20:yy + 32, x2:x2 + max(wbar, 2)] = (60, 60, 190)
        yy += 48
    _write_png(OUT / 'real_pair_landscape.png', fig)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--skip-real', action='store_true', help='skip the real-pair section')
    cli.add_argument('--skip-suite', action='store_true')
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out: dict = {'env': {'python': platform.python_version(), 'numpy': np.__version__,
                          'platform': platform.platform(),
                          'repo': str(REPO)}}
    t_start = time.perf_counter()
    synth_grid(out)
    print(f"synthetic: {out['synthetic']['by_features']}")
    graph_solve(out)
    g1, g2, g3 = out['graph_grid_consistent'], out['graph_grid_outlier'], out['graph_loop_distributed']
    print(f"graph_consistent: exact={g1['exact_recovery']} "
          f"max_dev={g1['max_deviation_from_start_px']}px "
          f"disconnected_untouched={g1['disconnected_untouched']} "
          f"rejected={g1['n_rejected']}")
    print(f"graph_outlier: gross_edge_rejected={g2['outlier_rejected']} "
          f"exact={g2['exact_recovery']} max_dev={g2['max_deviation_from_start_px']}px")
    print(f"graph_loop: distributed_displacement={g3['max_displacement_from_manual_px']}px "
          f"rejected={g3['n_rejected']} edges (documented regime)")
    print(f"graph_timing_us: {out['graph_timing_us_best_of_11']}")
    if not args.skip_real:
        real_pair(out)
        rp = out['real_pair']
        print(f"real_pair: base={rp.get('base_xy')} ridges={rp.get('ridges')} "
              f"identifiable={rp.get('identifiable')} "
              f"cold_multi={rp.get('multi', {}).get('cold_match_ms')}ms "
              f"warm_multi={rp.get('multi', {}).get('warm_match_ms')}ms")
    if not args.skip_suite:
        suite_status(out)
        print('suite:', out['test_suite']['summary'])
    out['wall_s'] = round(time.perf_counter() - t_start, 1)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (OUT / 'bench_results.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"wrote {OUT / 'bench_results.json'} (wall {out['wall_s']} s, peak RSS {out['peak_rss_mb']} MB)")


if __name__ == '__main__':
    main()