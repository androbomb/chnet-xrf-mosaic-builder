# To-do — MA-XRF Mosaic Builder

## Done
- [x] M0: upstream xrfraw Dataset read/write + mask/energy semantics verified; xrf_visualizer calibration/catalogue interfaces audited (KEEP/ADAPT/ADD/DEFER, plan accepted 2026-11-28); overlapping source cubes requested (putto + ragazzo_triste, `test_data/`, gitignored — folders created, files pending).
- [x] M1: four-format readers `data/readers.py` (vendored `load_cube` + budget checks, tested incl. real files via `XRF_MOSAIC_TEST_FILES`); secure WebDAV listing/fetch `data/webdav.py` (PROPFIND Depth:1, credential/redirect guards, bounded), fully mocked-HTTP tests (T13/T14); `.gitignore` created.
- [x] M2 (core): reference-point calibration in `processing/calibration.py` — `fit_calibration` (2-pt exact / >=3 OLS + residuals), `parse_decimal` (comma/dot), `parse_calibration_point`, `fit_energy_grid` (non-uniform-grid warning signal), `line_channel_range` (T16 helper); T15 tested. UI m/q state + energy-grid warning land in M4 with the app.
- [x] M2 (UI part, folded into M4): m/q state in the app + non-uniform energy-grid warning — shipped inside the M4 app (per-tile m/q from metadata, reference-point fit, live spectrum).
- [x] M3: Fusion engine `processing/mosaic.py` (`merge_tiles`): exact transforms, mask propagation, coverage 0/1/N, order independence, explicit 1 GiB working-data cap (`MemoryError`, cap-check tested). Streamed/chunked large-file writer deferred — the hard cap is the stated boundary (see mosaic.py docstring).
- [x] M4: Live Dash callbacks + interactive canvas + notebook/browser tests — four-stage app (`ui/app.py` + pure `logic.py`), canvas pointer-drag with integer-pixel commit, nudge/90°/flip, line windows, server-rendered PNG previews, server-side sessions (TTL 3600 s, T20). Browser E2E: 2-tile and 8-tile sessions (fetch, open, calibrate from metadata, align, nudge, drag, export + read-back); 81→85 pytest green.
- [x] M5: Four-format export + provenance + atomic write (`logic.generate_mosaic` → `xrfraw.write_dataset`, all four formats round-trip tested at logic level, NPZ also via browser E2E), `example.ipynb` (self-contained), README updated; deploy verification is the user's own (Docker/Apptainer out of scope).

## Later / decisions
- [ ] Consider a weighted mean when live-time/exposure metadata differs.
- [ ] Consider automatic stitching from image features, if requested.

## Blocked / not yet verified
- Actual WebDAV endpoint behavior untested (M1 is fully mocked; real endpoint pending from user).
- `app.run(jupyter_mode="inline")` not exercised in a live Jupyter (signature + `example.ipynb` ready).

## Verification log (append-only)
| Date | Check | Outcome |
| --- | --- | --- |
| 2026-11-28 | `PYTHONPATH=src python -m pytest -q tests/` | 28 passed, 1 skipped (Dash not installed); synthetic only |
| 2026-11-28 | M1: `PYTHONPATH=src …pytest -q tests/` with `XRF_MOSAIC_TEST_FILES` (2 legacy npz + real ome/fits) | 58 passed, 1 pre-existing warning; reader round-trips (h5/npz/ome/fits), budget-before-allocation, T14 mock matrix all green |
| 2026-11-28 | `…pytest -q tests/` with `XRF_MOSAIC_TEST_FILES` (4 real files) + new `test_previews` (3) + `test_generate_mosaic` all-format matrix (4) | 85 passed; xrfraw 0.1.5 suite 96 passed; mosaic now exports via public `xrfraw.write_dataset` (floor `>=0.1.5`) |
| 2026-11-28 | Browser E2E 8-tile (127.0.0.1:8765) | fetch 8 → open 8 → calibrate from metadata → cascade canvas → nudge tile1 (24,24)→(26,25) → drag tile2 (48,48)→(78,30) → export NPZ; read-back via `xrfraw.read_infer_type`: shape (216,232,256) uint32, m/q 0.01/0.05, all verification flags OK |
| 2026-11-28 | `load_cube` on real user data | `test_data/putto/` (10 H5 legacy) + `test_data/ragazzo_triste/` (7 NPZ calibrated legacy) read OK (field `array`) |
