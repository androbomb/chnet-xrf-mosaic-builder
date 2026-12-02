# Phase I — fixes detail

All changes are on branch `audit/pre-registration-baseline`, on top of baseline `351e87f`
(v0.1.0). Principle: smallest change that closes the finding; exact numerical
merge/count/mask semantics preserved (proven by SHA256 parity, see `BASELINE_BENCHMARKS.md`).

Files touched (5 src, 4 tests, 1 new benchmark):
- `src/xrf_mosaic/processing/mosaic.py`
- `src/xrf_mosaic/processing/__init__.py`
- `src/xrf_mosaic/ui/logic.py`
- `src/xrf_mosaic/ui/app.py`
- `tests/test_spectral_mosaic.py`, `tests/test_geometry.py`, `tests/test_generate_mosaic.py`,
  `tests/test_ui_scaffold.py`
- `benchmarks/merge_bench.py` (new — synthetic-only, fixed seed, one case per process)

## HIGH-01 — `processing/mosaic.py`

1. `merge_tiles(tiles, *, max_working_bytes=2 GiB, acc_budget_bytes=256 MiB)`:
   - Preflight now honestly accounts for **band-local** rebin temporaries
     (`bands × band_rows × cols × 8 B`) + accumulator against the budgets, and rejects with an
     actionable message before touching data (it previously under-counted because it assumed
     full-cube rebins that then actually happened per band — the cap was not the thing it
     claimed to be).
2. The rebin loop rebins the **band slice**: `conservative_rebin(cube[s0:s1], edges, target)`
   per output band, instead of rebinning the whole tile cube once per touched band.
3. Accumulation happens in-place into the target band where the `conservative_rebin` contract
   (always returns a new array) allows it.
4. New: `MosaicGeometry` (frozen dataclass: `height`, `width`, `depth`, `origin_xy`,
   `energy_edges`, `source_edges`, `oriented` — references, no copies) + `mosaic_geometry(tiles)`
   helper, both exported from `xrf_mosaic.processing`. `merge_tiles` returns
   `MosaicResult(..., geometry=geom)` so callers (including the metadata path) reuse one geometry
   computation.

Why 2 GiB default: the real mosaic (~480 MB uint32, ~1.26 GB with float working sets) fits;
the UI calls `merge_tiles` with defaults and does not expose the cap.

Tests: `test_spectral_mosaic.py::test_rebin_runs_only_on_band_slice`
(counting wrapper on `conservative_rebin` asserts every rebin input is a band slice),
`test_geometry.py::test_memory_cap_counts_rebin_temporaries` (preflight rejects when only the
rebin temporaries overflow the working budget).

## HIGH-02 — `ui/logic.py`

1. `export_metadata` is **geometry-only**: `geom = mosaic_geometry(tiles)`, no `merge_tiles`
   call. Geometry errors surface as `"Geometry: {type}: {exc}"`.
2. `_build_metadata(sess, tiles, geom, energy, m_f, q_f, n_events: int | None = None)`:
   - metadata-only path passes `n_events=None` → JSON field `n_events: null` (the mosaic was
     never computed, so no total is claimed);
   - post-merge path passes `n_events=int(result.counts.sum())`.
3. `"dtype"` is the constant `"uint32"` (mosaic output contract) instead of reading a
   `result.counts.dtype` that does not exist on the metadata-only path.

Test: `test_generate_mosaic.py::test_export_metadata_does_not_merge` (monkeypatches
`merge_tiles` to fail if called; asserts `n_events is None` and correct grid/edges).

## MEDIUM-03 — `ui/logic.py::set_transform`

1. All requested fields are validated into a **candidate** dict first; the session is updated
   with a single atomic commit (`sess.transforms[i] = candidate`) — a later field failure can
   no longer leave a half-updated transform.
2. Bool flags: `isinstance(raw, bool)` only (no truthy strings).
3. Numeric coordinates: must be integral (no `int(2.7)` truncation) and finite; the
   `int(float("inf"))` → `OverflowError` path is caught by the finiteness check (this error
   surfaced as an unhandled 500 during reproduction).

Tests: `test_transform_rejects_fractional_x`, `test_transform_partial_patch_is_atomic`,
`test_transform_flags_need_true_booleans`, `test_transform_rejects_nan_inf`.

## MEDIUM-04 — `ui/logic.py` metadata

1. `recreate` string corrected to the actual pipeline order: "rot90 = counter-clockwise 90deg
   steps via np.rot90, flip_x/flip_y = post-rotate flips".
2. Per-input `source_energy_edges` now from `geom.source_edges[i]` (first/last edge of that
   scan's own energy axis) instead of the global range.

Tests: `test_metadata_recreate_string_matches_pipeline`,
`test_metadata_source_energy_edges_per_scan` (includes reconstruction of the target grid from
metadata alone: `m = (max eD − min e0)/D`, `q = min e0 + (max eD − min e0)/(2D)`).

## MEDIUM-05 — `ui/logic.py` FITS export

1. Removed `note="FITS output is float32 (precision loss vs float64 mosaic)"` → `note=None`,
   with a comment pinning the read-back verification as the authority (2026-12-02).
2. Secondary: `status == "warning"` with `verify_err=None` now lists the failed read-back
   checks (`counts_exact`/`energy_ok`/`mask_ok`/`total_counts_ok`) instead of a bare message.

Tests: `test_fits_high_value_counts_roundtrip_exact` (hot pixel 16 777 217 = 2²⁴+1, FITS and
NPZ both bit-exact), `test_fits_export_does_not_claim_float32_loss` (no `note` in output).

## E2E-01 — `ui/app.py` (found during browser E2E)

Five early-error returns changed from 2-element tuples to flat one-value-per-output lists:

```
L760  _fetch:        return (_alert(out["error"], "bad"),) + (no_update,) * 3 + (True,)
L810  _open:         return (_alert(out["error"], "bad"),) + (no_update,) * 4
L983  _align:        return (_alert(out["error"], "bad"),) + (no_update,) * 5
L1186 _export_meta:  return (_alert(out["error"], "bad"),) + (no_update,) * 3
L1223 _generate exc: return (_alert(str(e), "bad"),) + (no_update,) * 3
L1226 _generate err: return (_alert(out["error"], "bad"),) + (no_update,) * 3
```

(the `True` keeps `open-btn.disabled=True` on fetch error, as before — only the shape changed.)

Test: `test_ui_scaffold.py::test_multi_output_error_returns_are_flat` (all five error paths via
the registered callbacks; verified RED on pre-fix code with the fix stashed).