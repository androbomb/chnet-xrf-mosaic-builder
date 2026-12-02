# MA-XRF mosaic — evidence package (2026-12-02)

**Scope:** initial independent Ponytail audit of the published `xrf-mosaic` v0.1.0 source and experimental *pairwise* registration benchmark using the two supplied original tiles plus the OME-TIFF metadata.

This package **does not modify the GitHub repository**, does not pretend to have applied fixes, and **does not include input measurement data**. The first phase must be completed and tested by the project agent before any production feature code is merged.

## Files

- `PHASE1_PONYTAIL_AUDIT.md` — prioritized code-level issues, specific locations and regression criteria.
- `PHASE2_REGISTRATION_BENCHMARK.md` — measured timing, actual MA-XRF scores, ambiguity analysis, limitations.
- `PHASE2_FEATURE_INCEPTION.md` — minimal numerical architecture, selected/all scopes, graph strategy and UI tests.
- `AGENT_PHASE1_KICKSTART.md` — paste into the project coding agent **first**.
- `AGENT_PHASE2_KICKSTART.md` — paste into the agent **only after the Phase-I exit gate**.
- `benchmark_registration.py` — executable standalone exploratory pairwise benchmark, numpy/tifffile/optional matplotlib.
- `test_registration_prototype.py` — deterministic synthetic tests of the standalone benchmark (not xrf_mosaic tests).
- `pair_results.json` — exact measured outputs.
- `ncc_score_landscape.npy` — score values for all integer shifts in search radius.
- `pair_diagnostics.png` — score landscape and original manual placement preview.

## Run with the uploaded data

Install `numpy tifffile pytest matplotlib` in your environment, then place the three provided files beside the script or pass their directory:

```bash
python benchmark_registration.py --data-dir /path/to/three/input/files --out ./benchmark_results --radius 32
python -m pytest -q test_registration_prototype.py
```

The `benchmark_registration.py` script expects filenames as supplied in this chat. The TIFF is read for metadata only; **no merged count cube is loaded**. Dataset paths and credentials are never included in the exported JSON.

## Caveats

- Benchmark is exploratory. **No independent ground truth** for the pair placement was supplied.
- The original NPZ contain only `img` arrays; their masks are assumed all acquired, as explicitly recorded in the TIFF provenance. The numerical prototype includes an optional mask-aware NCC interface with a synthetic mask test.
- Absolute timing is machine-dependent. Feature extraction and dataset loading are reported separately.
- Public raw source inspected through `raw.githubusercontent.com`; a repository checkout and full `xrf-mosaic` test suite were not available in this runtime. Do not equate this with a completed Phase-I exit gate.
