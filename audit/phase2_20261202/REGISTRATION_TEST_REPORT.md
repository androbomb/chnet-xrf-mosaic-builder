# Registration test report — Phase II (M1–M4)

Suite: `.venv/bin/python -m pytest tests/ -q` — **169 passed, 1 skipped**
(skipped: `tests/test_readers.py::test_real_files`, gated on optional data
paths that are not present in the benchmark environment). Run time
≈18 s (no GPU used; pure CPU).

The suite is split into pre-existing regression coverage (Phase I: readers,
calibration, geometry, mosaic export, previews, webdav, credentials, UI
scaffold) and Phase II registration coverage:

## Phase II tests (20 in `tests/test_registration.py` + 9 M3 in `tests/test_ui_scaffold.py`)

### M1 — pairwise registration (`match_pair`, `tile_features`, `choose_feature_windows`)

| Test | What it pins |
|---|---|
| `test_recovers_exact_shift_multi_feature` | exact integer shift recovery from a known synthetic offset, multi-feature |
| `test_total_only_ambiguous_multi_feature_wins` | total-only landscape can be ambiguous; the keV windows disambiguate |
| `test_mask_excludes_unacquired` | unacquired pixels are excluded from scoring; acquired zero-count pixels are valid data |
| `test_low_counts_poisson_robust` | recovery survives Poisson noise at low counts |
| `test_intensity_scale_invariant` | a global intensity scale on one tile does not move the solution (masked NCC is affine-invariant) |
| `test_x_ridge_flagged_y_identified` | per-axis ridge identifiability: a wide-x / narrow-y landscape flags x non-identifiable while y stays identifiable (the real-pair regime) |
| `test_axis_peak_shift_matches_best` | `axes[...]["peak_shift"]` is the shift value relative to the base (index − R), for zero and non-zero bases (regression: half-centred index formula) |
| `test_low_overlap_rejected` | candidates below `min_overlap` acquired pixels are not scored |
| `test_flat_overlap_invalid` | flat (zero-variance) overlaps produce no score, no fake peak |
| `test_auto_windows_deterministic_and_in_range` | `choose_feature_windows` is deterministic, within the common range, ≥1 keV apart |
| `test_spectral_cosine_high_for_same_texture` | sqrt-count spectral cosine is high (≈1) when the same texture is aligned — finalist validation behaves |
| `test_real_pair_reproduces_benchmark` | the real supplied pair: wide x ridge / identifiable y are reproduced, and **no unambiguous exact x shift is claimed** |

### M2 — graph solve (`solve_positions`, `Constraint`)

| Test | What it pins |
|---|---|
| `test_graph_exact_recovery_consistent_cycle` | consistent cycle: exact integer recovery, no rejections, anchor fixed |
| `test_graph_rejects_outlier_edge` | one gross inconsistent edge is rejected; the rest of the graph still lands exactly |
| `test_graph_disconnected_component_untouched` | a tile with no path to the anchor is left untouched and reported |
| `test_graph_selected_mode_only_selected_moves` | scope='selected' moves only the selected tile; anchor/other frozen |
| `test_graph_constraint_with_fixed_j_end` | constraint with the fixed endpoint as `j` folds with the correct sign (regression: sign bug in j-fixed folding) |
| `test_graph_radius_bound_verified_after_solve` | a correction exceeding R is refused outright (no silent clamp) |
| `test_graph_unidentifiable_axis_not_moved` | a non-identifiable axis carries no constraint: that axis is never moved |
| `test_graph_pure_no_mutation` | the solver never mutates its inputs; the proposal is a fresh container |

### M3 — UI logic (`optimise_placing`, apply/undo, inspector)

| Test | What it pins |
|---|---|
| `test_m3_optimise_proposal_is_pure` | optimise computes a `RegistrationProposal` without touching the session |
| `test_m3_apply_snapshots_and_undo_restores` | Apply stores a full snapshot; Undo restores it exactly |
| `test_m3_manual_edit_invalidates_undo` | a manual tile move after apply invalidates the stale snapshot |
| `test_m3_stale_proposal_refused` | applying a proposal computed on a stale session is refused |
| `test_m3_scope_validation` | scope/anchor/selected validation errors |
| `test_m3_all_scope_keeps_anchor` | scope='all' keeps the anchor exactly; both axes of the moving tile get the expected correction |
| `test_m3_inspect_overlap_native` | the inspector ROI is native-resolution (no PNG upscaling), hole-aware |
| `test_m3_callbacks_end_to_end` | the optimise/apply/undo callback chain end-to-end with real session state |
| `test_m3_layout_ids_present` | the M3 controls/ids exist in the layout |

## Acceptance-criteria mapping (Phase II inception doc, §4)

| # | Criterion | Evidence |
|---|---|---|
| 1 | Synthetic shifts known exactly, fixed orientations/flips | M1 tests above + M4 benchmark `synthetic` (exact recovery 96/96 over 8 orientations × intensity scales × holes × feature sets) |
| 2 | Identical keV windows despite per-scan ADC grids | `test_auto_windows_deterministic_and_in_range`, `test_line_channel_range_uniform_grid_edges`, `test_line_channel_range_nonuniform_grid`; benchmark real pair uses per-tile `(m, q)` |
| 3 | Masks, low-overlap and flat-region rejection | `test_mask_excludes_unacquired`, `test_low_overlap_rejected`, `test_flat_overlap_invalid` |
| 4 | Poisson / intensity robustness; total vs multi vs spectral | `test_low_counts_poisson_robust`, `test_intensity_scale_invariant`, `test_spectral_cosine_high_for_same_texture` + benchmark grid |
| 5 | Real pair: horizontal ambiguity, no silent exact-x claim | `test_real_pair_reproduces_benchmark` + benchmark `real_pair` (x ridge 65 px → non-identifiable; y ridge 1 px → identifiable; explicit claim field) |
| 6 | Multi-node graph: cycles, outliers, disconnections, rounding, anchor | M2 tests + benchmark `graph_*` scenarios |
| 7 | Selected vs All share one solver; R bound per tile | `test_graph_selected_mode_only_selected_moves`, `test_graph_radius_bound_verified_after_solve`, `test_m3_scope_validation`, `test_m3_all_scope_keeps_anchor` |
| 8 | Browser E2E (mouse, ROI inspector, progress, Undo, races) | **Deferred to the release phase** (dash-app-testing skill). Unit/callback-level coverage exists (`test_m3_callbacks_end_to_end`, `test_callbacks_registered_without_duplicate_outputs`); true browser E2E is the next gate, not M4 |
| 9 | CPU wall time and peak RSS cold vs warm | benchmark `real_pair` (cold/warm feature + match ms, read time, peak RSS) and `graph_timing_us_best_of_11` |
| 10 | Regression suite stays green; registration never modifies spectra/cubes | full suite 169 passed / 1 skipped; `test_graph_pure_no_mutation` + apply/undo snapshot tests pin non-mutation of the session |

## Known behaviour documented by the benchmark (not a defect)

- **Loop closure inconsistency is distributed, not rejected.** The per-edge
  residual gate (6 px) targets gross single-edge outliers. A 20 px error on
  one edge of a 4-cycle spreads to ≈5 px per edge (under the gate): the solve
  is reported with the displacement, no edge is rejected. A gross 50 px
  outlier on the same structure IS rejected and the rest recovers exactly.
- **Spectral cosine is a shape diagnostic.** It is high when the aligned
  overlap has matching per-pixel spectral shapes and drops for misaligned
  overlaps whose composition differs; it is **not** a calibrated
  probability and does not gate the match.