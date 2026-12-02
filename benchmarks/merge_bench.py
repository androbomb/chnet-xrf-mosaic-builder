"""Benchmark for merge_tiles row-band behaviour (synthetic data only).

Fixed-seed synthetic tiles, no measurement data. Run ONE case per process so
peak RSS attribution is clean:

    .venv/bin/python benchmarks/merge_bench.py --case S
    .venv/bin/python benchmarks/merge_bench.py --case L

Prints a JSON blob: timing, peak RSS, rebin call count and the ROW COUNT of
each rebin input (a band-local fix rebins slices; the pre-fix code rebins the
whole tile cube once per touched band). Includes an output checksum so the
pre/post results can be proven bitwise-identical.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time

import numpy as np

import xrf_mosaic.processing.mosaic as M
from xrf_mosaic.processing.mosaic import Tile, merge_tiles

_REBIN_INPUT_ROWS: list[int] = []
_ORIG_REBIN = M.conservative_rebin


def _counting_rebin(counts, *a, **k):
    _REBIN_INPUT_ROWS.append(int(np.asarray(counts).shape[0]))
    return _ORIG_REBIN(counts, *a, **k)


def case_s():
    rng = np.random.default_rng(42)
    counts = rng.poisson(3, (120, 160, 200)).astype(np.int32)
    mask = np.ones((120, 160), bool)
    mask[::7, ::11] = False
    tiles = [Tile(counts, mask, 0.0754, 0.526, x=0, y=0)]
    return tiles, dict(acc_budget_bytes=4 * 1024 ** 2)


def case_l():
    rng = np.random.default_rng(7)
    mask_a = np.ones((240, 320), bool)
    mask_a[100:120, :] = False  # non-acquired strip
    a = Tile(rng.poisson(3, (240, 320, 300)).astype(np.int32),
             mask_a, 0.0754, 0.526, x=0, y=0)
    b = Tile(rng.poisson(2, (240, 320, 300)).astype(np.int32),
             np.ones((240, 320), bool), 0.0751, 0.530,
             x=60, y=40, rot90=1, flip_x=True)
    return [a, b], dict(acc_budget_bytes=16 * 1024 ** 2)


def run(case: str) -> dict:
    tiles, kwargs = {"S": case_s, "L": case_l}[case]()

    M.conservative_rebin = _counting_rebin
    try:
        t0 = time.perf_counter()
        result = merge_tiles(tiles, **kwargs)
        wall = time.perf_counter() - t0
    finally:
        M.conservative_rebin = _ORIG_REBIN

    blob = hashlib.sha256()
    for arr in (result.counts, result.coverage, result.mask, result.energy_edges):
        blob.update(np.ascontiguousarray(arr).tobytes())

    height, width = result.counts.shape[:2]
    depth = result.counts.shape[2]
    band_rows = max(1, min(height, kwargs["acc_budget_bytes"] // (width * depth * 8)))
    tile_rows = [t.counts.shape[0] for t in tiles]

    return {
        "case": case,
        "tile_rows": tile_rows,
        "output_hwd": [int(v) for v in result.counts.shape],
        "band_rows": int(band_rows),
        "n_bands": int(-(-height // band_rows)),
        "rebin_calls": len(_REBIN_INPUT_ROWS),
        "rebin_input_rows": sorted(set(_REBIN_INPUT_ROWS)),
        "wall_s": round(wall, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "output_sha256": blob.hexdigest(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["S", "L"], required=True)
    args = ap.parse_args()
    print(json.dumps(run(args.case), indent=1))