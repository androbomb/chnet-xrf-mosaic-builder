# Registration methods — Phase II (M1–M3)

Production code: `src/xrf_mosaic/processing/registration.py` (pure numerics),
`src/xrf_mosaic/ui/logic.py` (proposal/apply/undo), `src/xrf_mosaic/ui/app.py`
(scoped controls, inspector). This document describes what is actually
implemented; measured numbers are in `REGISTRATION_BENCHMARKS.md`, coverage in
`REGISTRATION_TEST_REPORT.md`.

## 1. Immutable contract

- The user defines `rot90`, `flip_x`, `flip_y` and the initial integer
  position `(x, y)` of each tile. Registration modifies **x/y integers only**;
  orientation and the energy calibration are never touched.
- One numeric implementation serves both UI modes:
  - **Selected tile** — one tile moves (plus its neighbors' constraints are
    respected), the rest are fixed nodes;
  - **All tiles** — an anchor tile is fixed, all connected tiles may move.
- Maximum correction per tile is bounded by the search radius `R`
  (default ±32 px; ±16/±32/±64/±128 offered in the UI). The bound is
  re-verified **after** the graph solve, not only during pairwise search.
- The Python core is pure: it returns a `RegistrationProposal` plus
  diagnostics and never mutates the session. Applying the proposal is a
  separate, user-confirmed step (logic layer) with a full snapshot for Undo.

## 2. Data model

- Each tile is a raw cube `(Y, X, D)` of calibrated counts plus a boolean
  acquisition mask (`True` = acquired). Unacquired pixels are excluded from
  scoring; **acquired** pixels with zero counts are valid data and are kept.
- The user's orientation transform (rot90 on (Y,X), then flips) is applied
  once per tile — `mosaic._oriented` — producing the oriented cube and
  oriented mask. All registration math runs on oriented cubes.
- Energy calibration is per-scan `(m, q)` with channel centres
  `E[k] = m*k + q` (non-uniform grids also supported via the `energy`
  parameter of `line_channel_range`). Features are integrated in keV windows,
  so tiles with different ADC grids are comparable.

## 3. 2-D numeric features (`tile_features`)

- `tile_features(cube, m, q, windows, half_width)` builds, for one oriented
  cube:
  - `total` — the sum over all channels;
  - one map per keV window — the sum over the channels of a window of half
    width `half_width` (default 0.20 keV) around each centre.
- Feature maps are **not** resampled, normalised or re-binned; no copies of
  full cubes are written. Feature construction is cached in the UI session
  and invalidated when the calibration or orientation changes.
- `choose_feature_windows(tiles, n_windows=3, ...)` auto-selects window
  centres common to **all** tiles of the pair/session: candidate centres on a
  grid over the common calibrated range, scored by the mean acquired-pixel
  spatial variance of the window sum across tiles, with a minimum 1 keV
  centre separation. Deterministic; returns `()` (match on `total` only)
  when the common range is too small. This keeps the low-variance
  "total-only" case from dominating and is pair-level, not per-tile.

## 4. Pairwise local search (`match_pair`)

- Exhaustive integer-shift search: every `(sx, sy)` in
  `[-R, R] × [-R, R]` around the manual base position, where the shift is the
  correction applied to the user's placement.
- For each shift, the **candidate-dependent intersection** of the two
  oriented tiles is computed (`_overlap_slices`); candidates with less than
  `min_overlap` (default 2500) actually-acquired pixels are discarded — this
  rejects low-overlap and edge-of-field placements.
- Score = mean of **masked Pearson NCC** over the feature keys (NCC is
  affine-invariant per feature, so intensity scale differences between scans
  do not bias the score). Any NaN feature (e.g. a flat window) discards the
  candidate — flat/periodic low-information overlaps are not scored.
- Top-K (default 8) spatially distinct candidates (min. 5 px apart) are kept,
  and a baseline score at the manual position `(0, 0)` is recorded.
- **Per-axis identifiability (non-fictitious confidence):** for each axis the
  profile `max over the other axis` is taken and the ridge width — the number
  of positions within `ridge_tol` (0.05) of the profile maximum — is
  measured. An axis is *identifiable* only if its ridge width is
  `<= identifiable_ridge` (default 9 px). A wide ridge means the data cannot
  locate that axis; the UI reports it and the solver will not move that axis
  from a non-identifiable constraint. No percentage-style confidence
  numbers are emitted.
- **Spectral finalist validation:** when the oriented full cubes are
  available, each finalist's overlap gets a mean per-pixel cosine of the
  square-root (variance-stabilised for Poisson-like counts) energy spectra,
  on a deterministic even spatial sample (≤512 px). This is a diagnostic
  reported in the status; it is **not** a calibrated probability and does not
  gate the match.

## 5. Graph solve (`solve_positions`)

- Pair constraints from `match_pair`: for a pair (i, j) with a reliable match,
  the constraint is `p_j = p_i + (dx, dy)` where `(dx, dy)` is the
  base-relative placement after the shift. A weight encodes match quality
  (score-based), and per-axis `identifiable_*` flags: an axis the matcher
  could not locate contributes **no constraint** on that axis.
- The solve is a single robust weighted least squares per axis on the
  integer-valued variables `(x_i, y_i)`:
  - a weak prior (`prior_weight` 0.01) toward each tile's manual position
    keeps the system positive-definite and resists large drift;
  - two-pass Huber IRLS (c = 4 px) down-weights inconsistent edges;
  - a final solve without any edge whose residual exceeds
    `reject_residual_px` (6 px); rejected edges are reported with their
    residual and reason.
- Fixed endpoints: the anchor (and, in selected mode, the non-selected tiles)
  are folded into the right-hand side of the constraint equations. All three
  folding cases (both free / i fixed / j fixed) are exercised by tests.
- Components with no path to the anchor are **untouched** (not moved, not
  solved); a disconnected tile keeps its manual position and is reported as
  such.
- Integer rounding happens on the proposal; every proposed tile is verified
  to lie within `R` of its manual position — corrections out of range are
  refused, never clamped silently.
- Output: `RegistrationProposal` — initial/proposed positions, anchor,
  scope, accepted/rejected edges, per-tile quality, diagnostics. Pure: the
  session is mutated only by the explicit apply step.

## 6. UI integration (M3)

- `Optimise placing` with scope **Selected tile** (the chosen tile, others
  fixed) or **All tiles** (anchor fixed); radius selector; progress status;
  per-tile status line `[dx, dy], overlap, NCC, accepted/rejected reason`.
- The proposal is pure; **Apply** writes the change into a session
  `undo_snapshot` (complete transforms snapshot) — `Undo optimise` restores
  it atomically. A manual tile move after apply invalidates the snapshot, and
  a stale proposal (session changed since computation) is refused, so Undo
  can never overwrite newer user edits.
- **Inspect overlap** is an independent native-resolution inspector: the ROI
  under the cursor shows the actual pixel values of both tiles (plotly crops
  at 1×/2×/4×/8×, hole-aware — unacquired pixels are shown as such, not
  upsampled from a PNG). Colormap/energy stay synchronised with the canvas.
  There is deliberately no Before/After view.

## 7. Limitations and non-claims

- On the supplied real pair the score landscape is **ambiguous in x** and
  better identifiable in y (Phase I finding, reproduced in the M4
  benchmark). The code therefore does not auto-claim an exact x shift; the
  axis is flagged non-identifiable and left to the user.
- Higher NCC does not by itself establish a geometrically correct
  registration; no ground-truth alignment is supplied with the data.
- Spectral cosine is a diagnostic, dominated by shared pigment composition
  and background; it requires spatial texture and is never reported as a
  calibrated confidence.
- The exhaustive ±R search is the right tool for the tile sizes of this
  dataset (~140×280 px); a coarse-to-fine path for much larger tiles is a
  documented extension point, not implemented.