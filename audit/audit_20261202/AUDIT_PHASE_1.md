# Phase I — Ponytail audit: findings status

Package: `xrf-mosaic` v0.1.0 · Date: 2026-12-02
Baseline SHA: `351e87f0c52dd99492e14d0e1258c15f106cec65` (tag `v0.1.0`)
Branch: `audit/pre-registration-baseline` (created from baseline; fixes committed separately, no push)
Scope: reproduce/falsify the 5 findings from `package/PHASE1_PONYTAIL_AUDIT.md` with failing
targeted tests, minimal local fixes, E2E, pre/post benchmark. **No** Phase-II features
(registration, optimise placing, graph, new UI) were implemented.

Method: every finding was first attempted for **reproduction with a targeted test that fails
before the fix** (RED). A claim that cannot be reproduced on the actual code/data is recorded
as **falsified**, not "fixed". Fixes are the smallest change that makes the reproducing test
pass while preserving exact merge/count/mask semantics.

## Findings summary

| ID | Severity | Claim (short) | Status | Evidence |
|----|----------|---------------|--------|----------|
| HIGH-01 | HIGH | Rebin runs on the whole tile cube per energy band; memory cap does not count rebin temporaries | **FIXED** (reproduced) | 2 RED→GREEN tests; benchmark parity + 14× / −47 % RSS |
| HIGH-02 | HIGH | "Metadata only" export performs the full merge and reports a real `n_events` | **FIXED** (reproduced) | 1 RED→GREEN test; live E2E: `n_events: null` in metadata-only file |
| MEDIUM-03 | MEDIUM | Coordinate coercion (`int(float)` truncation), partial transform mutation, weak bool flags, unhandled `OverflowError` | **FIXED** (reproduced) | 4 RED→GREEN tests (incl. `inf` → `OverflowError` found during repro) |
| MEDIUM-04 | MEDIUM | Provenance `recreate` string contradicts the actual orientation pipeline; per-input `source_energy_edges` missing/wrong | **FIXED** (reproduced) | 2 RED→GREEN tests; confirmed also in the real OME metadata of the downloaded mosaic |
| MEDIUM-05 | MEDIUM | FITS export claims float32 precision loss for high counts | **FALSIFIED on data; misleading note removed** | Round-trip of 16 777 217 (2²⁴+1) is **bit-exact** through FITS and NPZ (2 tests GREEN); only the misleading UI note was real and was removed |
| E2E-01 | MEDIUM (new) | Five multi-output UI callbacks return a 2-element tuple on error paths → Dash `SchemaLengthValidationError` → HTTP 500 instead of the alert | **FIXED** (found during browser E2E, reproduced in browser + unit) | 1 RED→GREEN regression test; browser E2E: all error paths now show the alert |

No HIGH or MEDIUM finding is left open; no waivers needed.

## HIGH-01 — rebin per band + honest memory accounting (FIXED)

Claim: `merge_tiles` called `conservative_rebin` on the **entire** tile cube once per touched
energy band, and the `max_working_bytes`/`acc_budget_bytes` preflight did not count the rebin
temporaries, so the stated cap was not enforced.

Reproduction (RED before fix):
- `tests/test_spectral_mosaic.py::test_rebin_runs_only_on_band_slice` — counted rebin calls
  and their input row counts: pre-fix every rebin saw the full tile rows.
- `tests/test_geometry.py::test_memory_cap_counts_rebin_temporaries` — preflight rejected a
  case whose rebin temporaries overflow the working budget.

Fix (smallest change, in `src/xrf_mosaic/processing/mosaic.py`): rebin is band-local
(`conservative_rebin(cube[s0:s1], edges, target)` per output band), preflight honestly counts
band-local rebin temporaries + accumulator against the budgets, in-place accumulation where the
existing `conservative_rebin` contract (always returns a new array) allows it. New exported
helper `mosaic_geometry` / dataclass `MosaicGeometry` (shared with the metadata path, see
HIGH-02). Numerical semantics unchanged: see `BASELINE_BENCHMARKS.md` — output SHA256
**identical** pre/post on both benchmark sizes.

## HIGH-02 — metadata-only export must not merge (FIXED)

Claim: `export_metadata` called the full `merge_tiles` and reported `n_events` from the merged
cube, so a "metadata only" operation paid the full merge cost and claimed a total it had
computed (fine only because it merged) — but the UI presents it as cheap/no-compute, and the
metadata contract says `n_events` must be unknown when the mosaic was not computed.

Reproduction (RED before fix): `tests/test_generate_mosaic.py::test_export_metadata_does_not_merge`
— monkeypatched `merge_tiles` to record the call; pre-fix it was called and `n_events` was non-null.

Fix: `src/xrf_mosaic/ui/logic.py::export_metadata` now builds geometry only
(`mosaic_geometry(tiles)`, no merge), and `_build_metadata(..., n_events=None)` for that path.
The post-merge export path still passes `n_events=int(result.counts.sum())`. Live E2E verified:
metadata-only export writes `n_events: null`; post-NPZ-export sidecar carries the real total.

## MEDIUM-03 — transform input coercion + atomicity (FIXED)

Claim: `set_transform` truncated fractional coordinates via `int(float)`, applied partial
mutations before validating all fields (leaving the session half-updated on a later failure),
accepted truthy strings for boolean flags, and `int(float("inf"))` raised an unhandled
`OverflowError` in the callback (found during reproduction).

Reproduction (RED before fix), all in `tests/test_generate_mosaic.py`:
- `test_transform_rejects_fractional_x`
- `test_transform_partial_patch_is_atomic`
- `test_transform_flags_need_true_booleans`
- `test_transform_rejects_nan_inf`

Fix: `set_transform` validates a **candidate** dict for all requested fields first and commits
atomically (`sess.transforms[i] = candidate`); bools require `isinstance(raw, bool)`; numerics
must be integral and finite (covers the `OverflowError` path). No other semantics touched.

## MEDIUM-04 — provenance orientation + per-scan energy edges (FIXED)

Claim: the `recreate` provenance string described an orientation order that contradicts the
pipeline (pipeline: `np.rot90` **counter-clockwise** first, then post-rotate flips), and the
per-input `source_energy_edges` field carried the global range instead of each scan's own edges.

Reproduction (RED before fix), in `tests/test_generate_mosaic.py`:
- `test_metadata_recreate_string_matches_pipeline`
- `test_metadata_source_energy_edges_per_scan` (also asserts the target grid is recoverable
  from metadata alone)

Independently confirmed on the real data: the downloaded OME mosaic
(`test_data/ragazzo_triste/mosaic_ragazzo_triste.ome.tif`, gitignored) carries the same wrong
string in its metadata.

Fix: string now reads "rot90 = counter-clockwise 90deg steps via np.rot90, flip_x/flip_y =
post-rotate flips"; `source_energy_edges` per input comes from `geom.source_edges[i]`
(first/last edge of that scan's own energy axis).

## MEDIUM-05 — FITS precision claim (FALSIFIED on data; note removed)

Claim: "FITS output is float32 → precision loss vs the float64 mosaic" for high count values.

Verification: the xrfraw FITS writer stores uint32 natively (BZERO offset) and `read_fits`
returns uint32; `_adapt_xrfraw` reads counts back unmodified. Round-trip test with a hot pixel
set to **16 777 217** (2²⁴+1, beyond float32's exact-integer range) is bit-exact for both
FITS and NPZ: `tests/test_generate_mosaic.py::test_fits_high_value_counts_roundtrip_exact`
(`counts_exact` and `total_counts_ok` both True). The precision-loss claim is therefore
**falsified on the actual data path**.

The one real defect was the misleading UI note itself (`"FITS output is float32 (precision
loss vs float64 mosaic)"`), which contradicted the verified format behaviour. It was removed
(`note=None`) and a comment pins the read-back verification as the authority. Guard test:
`tests/test_generate_mosaic.py::test_fits_export_does_not_claim_float32_loss`. Secondary fix in
the same code path: the `status == "warning"` branch now names the failed read-back checks
instead of a bare message.

## E2E-01 — non-flat error returns in multi-output callbacks (NEW, FIXED)

Found during the browser E2E run (the first "open with nothing selected" click returned
HTTP 500 with `dash.exceptions.SchemaLengthValidationError` in the server log). Root cause:
five early-error returns in `src/xrf_mosaic/ui/app.py` returned a 2-element tuple
`(alert, (no_update,)*k)` while their callbacks declare 4–6 outputs, so Dash rejected the
payload and the user saw a 500 instead of the alert. Locations (all fixed to flat
`(alert,) + (no_update,)*k`, with the one intentional non-`no_update` value kept):

| Callback | Error return (pre-fix) |
|----------|------------------------|
| `_fetch` (line 760) | `alert, (no_update,)*3, True` |
| `_open` (line 810) | `alert, (no_update,)*4` |
| `_align` (line 983) | `alert, (no_update,)*5` |
| `_export_meta` (line 1186) + except path (line 1226) | `alert, (no_update,)*3` |
| `_generate` except path (line 1223) | `alert, (no_update,)*3` |

Regression test: `tests/test_ui_scaffold.py::test_multi_output_error_returns_are_flat`
(exercises all five error paths against the registered callbacks; RED on pre-fix code,
verified by `git stash` of the fix).

Browser E2E after fix (real Dash server, real browser, synthetic 2-tile NPZ data):
- fetch error (bad dir) → alert, no 500
- open with no selection → "Select at least one file." alert, no 500 (the original 500 trigger)
- full flow: open 2 cubes → "All calibrated ✓" → align (2 tiles, pitch verified) → nudge transform
- NPZ export: `shape [64, 74, 60]`, uint32, `max coverage 2`, read-back
  `counts_exact=OK, energy_ok=OK, mask_ok=OK, total_counts_ok=OK`; sidecar metadata carries the
  real `n_events`, per-scan `source_energy_edges`, corrected `recreate` string
- metadata collision → polite "no implicit overwrite" alert (was a 500 path)
- metadata-only export → `n_events: null` in the written JSON (HIGH-02 live)

## Test suite progression (single command each: `.venv/bin/python -m pytest -q`)

| Stage | Result |
|-------|--------|
| Baseline `351e87f` | 128 passed, 1 skipped |
| + HIGH-01 | 130 passed, 1 skipped |
| + HIGH-02 | 131 passed, 1 skipped |
| + MEDIUM-03 | 135 passed, 1 skipped |
| + MEDIUM-04 | 137 passed, 1 skipped |
| + MEDIUM-05 | 139 passed, 1 skipped |
| + E2E-01 (final, incl. all of the above) | **140 passed, 1 skipped** |

## Gate to Phase II

- No HIGH/MEDIUM finding left open without a written waiver: **satisfied** (5/5 closed + 1 new closed).
- Regression suite green: **satisfied** (140 passed, 1 skipped — the skip is the pre-existing
  conditional test present at baseline).
- Browser E2E green: **satisfied** (all error paths show alerts; full export flow verified).
- Baseline SHA + performance recorded: **satisfied** (see `BASELINE_BENCHMARKS.md`).

## Known limits / notes (not blockers)

- `xrfraw` `write_npz` (dependency, `io.py:95`) leaves a 0-byte `*.part` temp behind after a
  successful write (`mkstemp` file is never unlinked; only the `tmp + ".npz"` is renamed).
  Harmless (0 bytes), upstream of this package — reported here for the xrfraw maintainer.
- The downloaded real OME mosaic (37.2 MB compressed) is the compressed form of the ~480 MB
  estimate used for Phase-II budgeting; uncompressed size to be confirmed when the Phase-II
  registration benchmark runs on it.
- Benchmark machine: WSL2, 24 cores, 15.5 GB RAM; absolute wall times are machine-specific,
  the pre/post ratios and RSS deltas are the intended signal.