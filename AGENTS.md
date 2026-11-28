# AGENTS.md — MA-XRF Mosaic Builder

Read this file, `operational_plan.md`, `scientific_notes.md`, `docs/data_contract.md`,
`docs/test_plan.md` and `to_do.md` before changing code.

## 0. Bootstrap / authority

- Confirm the actual project root (`pwd`, `ls`, `stat`) before any edit. The root is
  the new repository, **not** the data directory. Never assume absolute paths.
- The user has approved **a template and executable numerical reference tests**, not
  an unreviewed full release. First audit current upstream APIs, present an M0
  implementation plan and obtain the go-ahead before scope-changing edits.
- Verify whether the three reference projects exist locally. If not, use their
  published documentation or obtain source copies without silently assuming
  unpublished internal APIs. CHerakoi is UI inspiration, NOT required runtime code.
- Inspect actual source data only if supplied; start from headers/metadata and
  small samples. Synthetic tests do not validate real file interoperability.
- The data source might be local to the **server**, not the viewer's laptop.

## 1. Frozen user scope (confirmed 2026-11-28)

Create an application to stitch **N MA-XRF cubes** `(H_i,W_i,D)` into one
`(H_f,W_f,D)` with equal pixel pitch but differing spatial sizes. Four vertically
arranged (preferably collapsible) steps:

1. Local directory OR authenticated/anonymous WebDAV directory -> `Fetch data`.
2. List eligible `.npz`, `.h5`, `.ome.tif[f]`, `.fits` files **without opening**,
   prechecked -> `Open selected data`.
3. N rows: total XRF map | total spectrum | energy calibration `E=m ADC+q`;
   values from metadata when present, user editable; reference-point calibration
   like dash-xrf-visualizer. `All calibrated: True/False` live state, only then
   enable `Align maps`.
4. Draggable resizable alignment canvas with characteristic XRF line selector
   and integration keV range, plus orthogonal rotation/flip and integer pixel
   translation; export selector NPZ/H5/OME-TIFF/FITS (default OME-TIFF);
   `Generate single MA-XRF`. Uncovered pixels: zeros; single-covered: its
   measured counts; overlap: integer-rounded **mean**, valid pixels only.

Confirmations: rotations 0/90/180/270, horizontal/vertical flips; uniform
spatial pixel size; energy grids may differ and require **count-conserving
spectral redistribution** onto a single common grid. Keep final spectral depth D.
UI: Plotly Dash within notebooks, DARKLY with INFN blue `#4196B4`;
lean code; formats shared with `chnet-xrf-raw-data-converter` v0.1.4 or newer
(verify API/compatibility); Jupyter usage like dash-xrf-visualizer.

## 2. Non-negotiable scientific invariants

- Cube order `(Y,X,D)`; mask `(Y,X)` **bool**. `mask=False` does NOT mean zero count.
- Energy centres: `E[k] = m*k+q`, units **keV**, with m>0. Document whether
  calibration is applied or merely present in metadata. No invented calibration.
- Treat each ADC channel as a histogram bin. Its edges are `E[k] ± m/2`.
  Redistribute counts by fraction of bin-width overlap onto D uniformly spaced
  bins spanning the **union of all source energy-bin extents**. This is a
  piecewise-uniform within-bin assumption, not a claim of reconstructing
  individual photon energies. Maintain float64 intermediates.
- Spectral sums per measured pixel conserve counts in floating precision
  **before** averaging and final integer rounding. Rounding can change sums.
- Transform spatial axes ONLY, never the spectral channel dimension: numpy
  `rot90` on `(0,1)`, then flip-x (axis 1), then flip-y (axis 0). The `(x,y)`
  offset defines the transformed tile's TOP LEFT in the global pixel canvas.
  Negative offsets are legal and are normalized at export.
- Coverage is the number of **measured** contributing scans, not the number
  of images under a pixel. Preserve `mask`, coverage map (as metadata/auxiliary
  dataset when supported) and global origin. Detect no-data vs valid zero.
- Fuse as `mean` over measured scans followed by `round-half-up` for nonnegative
  counts (0.5 -> 1), once, then cast to an integer dtype after overflow check.
- Do not confuse count-preserving energy rebin with integer-preserving output.
- Do NOT silently assume equal exposure/live time; unweighted mean is user's
  chosen MVP rule. Surface per-file exposure differences if metadata provides
  them; retain optional normalized/weighted fusion for a future decision.
- No automatic spatial resampling, arbitrary rotation, image registration,
  exposure correction or per-element spectral unmixing in MVP.
- No output file overwrite without explicit user intent; write atomically when
  backend supports it; re-read and validate every supported format.

## 3. Lean code, boundaries and reuse

- Order of preference: reuse upstream public API > stdlib/NumPy > minimal
  dependency > new abstractions. No JAX/GPU unless benchmarks establish need.
- `data/`: discovery and format adapters; validate metadata and shape; no Dash.
- `processing/`: pure NumPy geometry/rebin/mosaicing, no IO/Dash.
- `ui/`: Dash factory, responsive sections, callback helpers; keep large cubes
  server-side and send 2D previews only; no expensive browser-side cube copies.
- No shared mutable global cube registry across users. Sessions require isolation
  and bounded lifetime, particularly when hosted in Jupyter for colleagues.
- Inspect exact `xrfraw` public Dataset/write APIs before writing the adapter.
  Do not force a reconstructed Dataset signature from assumptions.
- `xrf_visualizer` code should be copied/adapted only after verifying its license
  and current interfaces; extracting line references/calibration functions is
  preferable to bringing its entire UI as a transitive dependency.
- No duplicate schema/parsers if `xrfraw` already provides them.
- Before editing: inspect callers, tests and downstream affected formats.
- Validation, error handling, credential isolation and accessibility are never
  "extra boilerplate" to remove.

## 4. Numerical / memory / tests

- Unit tests for every non-trivial branch and bug fix. Golden fixture with
  **non-square asymmetric** tile to catch transposition/flip errors.
- Test input order permutations, coverage=0/1/N, measured zero, source masks,
  negative offsets, all orientation operations, distinct energy calibrations,
  fractional-bin redistribution and round-half-up boundary.
- Distinguish current tests in `tests/` (synthetic NumPy only) from planned M1–M5
  I/O, WebDAV and browser integration tests. **Never label skipped tests PASS.**
- Track estimated allocation and allow bounded memory. Existing
  `merge_tiles` is a **small-cube reference**, not the large-data streaming
  implementation. Plan spatial/spectral chunked processing with actual file
  backend capabilities before processing gigabyte cubes.
- Test all four exports through round-trip using installed xrfraw APIs plus
  per-format mask/calibration/axis/metadata comparisons; note limitations.
- Do not silently cast float data into uint32 if counts exceed range.
- Perf metrics must name host, input geometry, backend, peak RSS and duration;
  no invented speedups or unsupported GPU claims.

## 5. Data access and security

- `Fetch data` is metadata listing only, does not open/load multi-GB cubes.
- Server-side WebDAV: optional username + password/app-token; do not put secrets
  into client-visible `dcc.Store`, browser localStorage, query strings,
  logs, telemetry, persisted project JSON, cookies or saved exceptions.
- Prefer HTTPS. Validate URL/host, prohibit unsafe schemes and redirects with
  credentials, mitigate SSRF if deployed multi-user (restrict destinations).
- Bounded listing, download sizes and timeouts. Do not unzip/unpickle remote
  content. Validate file headers and internal shapes after selection.
- Directory traversal, symlinks, output location and file collisions require
  explicit policies. Source URLs and paths can be sensitive: redact logs.
- A public sharing link is not automatically equivalent to a WebDAV endpoint;
  distinguish both in UI and error messages.

## 6. Project docs and verification etiquette

- `operational_plan.md`: scope, milestones and acceptance gates.
- `scientific_notes.md`: numerical definitions and test examples.
- `docs/data_contract.md`: I/O and serialization, pending upstream validation.
- `docs/ui_spec.md`: page flow, interactions, performance.
- `docs/test_plan.md`: exact golden tests and pending integration tests.
- `to_do.md`: Now/Next/Later/Blocked + executed verification log.
- `timeline.md`: append-only dated decisions.
- `README.md`: tell the truth about M0 scaffold vs functioning application.
- Do not publish, push or delete source material without specific authorization.
- End every task: changes, executable checks and exact results, open risks.

## 7. Jupyter / Dash conventions

- App factory `build_app()` should work without initial data; notebook:
  `app.run(jupyter_mode="inline", debug=False, jupyter_height=1000)`.
- Use dbc `DARKLY` and `#4196B4`; vertical accordion with 4 stages,
  stage 3 responsive columns map | spectrum | calibration. The alignment
  canvas gets the largest width; do not inherit legacy fixed 5/7 layout.
- For calibration m/q text inputs accept dot and comma decimals with a shared,
  tested numeric parser. Multiple calibration reference peaks: at least 2;
  more than 2 -> linear least squares with diagnostics.
- Plotly relayout and drag interactions must tolerate null/stale events.
  Choose minimal technology that reliably supports per-layer dragging;
  don't invent Plotly drag behavior without browser verification.
- Test callbacks directly and a real browser happy path when possible.

## 8. External references and source-of-truth hierarchy

- User's confirmed specification above > scientific test invariants > the
  repository's code > current upstream docs. Explain any detected conflict.
- https://github.com/androbomb/dash-xrf-visualizer
- https://github.com/androbomb/chnet-xrf-raw-data-converter
- https://github.com/cherakoi/cherakoi.github.io
- Upstream `xrfraw` API has documented `read_ome`, `read_fits`, `write_dataset`;
  inspect installed package and code for NPZ/HDF5 reader and Dataset signature.
