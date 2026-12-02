# Phase I — baseline benchmarks

Recorded 2026-12-02 for the Phase-II gate. Pre-fix numbers were taken on the untouched
baseline code (`git stash` of the fixes); post-fix numbers on the final Phase-I code.
Raw JSON: `bench/pre_{S,L}.json`, `bench/post_{S,L}.json`; interactive chart:
`bench/merge_bench_pre_post.html` (plotly, self-contained).

## Environment

| Item | Value |
|------|-------|
| Host | WSL2, 24 cores, 15.5 GB RAM |
| Python | 3.12.16 |
| dash | 4.5.2 |
| numpy | 2.5.5 |
| xrfraw | 0.1.5 |
| xrf-mosaic | 0.1.0 |
| Baseline SHA | `351e87f0c52dd99492e14d0e1258c15f106cec65` (tag `v0.1.0`) |
| Branch | `audit/pre-registration-baseline` |

Benchmark harness: `benchmarks/merge_bench.py` — synthetic Poisson data only (fixed seeds),
counting wrapper around `conservative_rebin`, one case per process for clean peak-RSS
attribution, SHA256 of the merged output for parity. **No measurement data used.**

Commands:

```
.venv/bin/python benchmarks/merge_bench.py --case S   # ~0.05 s
.venv/bin/python benchmarks/merge_bench.py --case L   # ~0.5 s post-fix, ~6.5 s pre-fix
```

## Case definitions

- **S**: one 120×160×200 tile (Poisson λ=3, int32), mask with a 1/77 sparsity pattern,
  8 output bands, `acc_budget_bytes=4 MiB`.
- **L**: two 240×320×300 tiles (Poisson λ=3, int32) with different calibrations and one
  non-acquired strip, 18 output bands, target 360×320×300.

## Results

| Metric | S pre | S post | L pre | L post |
|--------|-------|--------|-------|--------|
| rebin calls | 8 | 8 | 29 | 29 |
| rebin input rows (max) | 120 (full cube) | 16 (band slice) | 320 (full cube) | 21 (band slice) |
| wall time | 0.198 s | 0.042 s | 6.464 s | 0.452 s |
| peak RSS | 197.2 MiB | 81.7 MiB | 953.6 MiB | 501.2 MiB |
| output SHA256 | `7430ebfe…c0a` | `7430ebfe…c0a` | `14eb5ea2…23` | `14eb5ea2…23` |

- **Numerical parity: bitwise-identical output** (same SHA256 pre/post, both sizes) — the fix
  changes where/what is rebinned, not the result.
- **L: ~14.3× faster** (6.464 s → 0.452 s), **peak RSS −47 %** (953.6 → 501.2 MiB).
- **S: ~4.7× faster** (0.198 s → 0.042 s), **peak RSS −59 %** (197.2 → 81.7 MiB).
- Rebin call count is unchanged (one per output band, as designed); what changed is the input
  each rebin sees: full tile cube → the single band slice.

## E2E baseline (synthetic 2-tile NPZ pair)

Real Dash server + browser, files `t1.npz`/`t2.npz` (seeded, gitignored scratch area):

- Mosaic: `shape [64, 74, 60]`, uint32, total counts 972 169, `max coverage 2`.
- Read-back verification after NPZ export: `counts_exact=OK, energy_ok=OK, mask_ok=OK,
  total_counts_ok=OK`.
- Sidecar metadata: real `n_events` (972 169), per-scan `source_energy_edges`
  (`[0.045, 0.645]` both scans in this synthetic pair), corrected `recreate` string.
- Metadata-only export: `n_events: null` (no merge performed).
- All five UI error paths (bad fetch dir, open with no selection, meta/export collisions)
  render alerts; no HTTP 500 (pre-fix: 500, see `AUDIT_PHASE_1.md` E2E-01).

## Test-suite baseline

`.venv/bin/python -m pytest -q`

| Stage | Result |
|-------|--------|
| Baseline `351e87f` | 128 passed, 1 skipped |
| Final Phase I (all fixes + regression tests) | **140 passed, 1 skipped** |

The 1 skipped test is present at baseline (conditional on an optional dependency) and is not
caused by Phase I.

## Limits

- Absolute wall/RSS numbers are machine-specific; the pre/post ratios are the signal.
- L-case peak RSS post-fix (501 MiB) is dominated by the two input cubes + target, not by
  rebin temporaries — consistent with the band-local accounting fix.
- Real-data numbers on the ~480 MB OME mosaic are deferred to the Phase-II registration
  benchmark (data stays local/ gitignored).