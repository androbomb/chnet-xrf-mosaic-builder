# MA-XRF Mosaic Builder — Operational plan

Status: user geometry/spectral choices confirmed 2026-11-28. M0 template
preparation and reference scientific tests performed; real source code audit
of installed upstream versions and actual file E2E not yet performed.

## 0. Principle

Preserve the original agent-template discipline and PyPI/uv/Jupyter/deploy
conventions, but remove inherited assumptions of the fixed 5/7 dashboard
and compulsory JAX. This is a new mosaicing pipeline, not a port of an older
MA-XRF mosaic application.

## 1. Requirements and scope

| Requirement | Treatment |
| --- | --- |
| N cubes with different H/W, same D | REQUIRED |
| Local directory and password-protected or anonymous WebDAV listing | REQUIRED |
| Format choice NPZ/H5/OME-TIFF/FITS, default OME-TIFF | REQUIRED |
| Preview total map + total spectrum for every cube | REQUIRED |
| Metadata-based editable m/q + reference-point calibration | REQUIRED |
| All calibrated reactive state | REQUIRED |
| Free canvas placement with snapped integer translations | REQUIRED |
| Rot90 and horizontal/vertical flips | REQUIRED |
| Uniform spatial pixel pitch | ASSUMED/verify metadata when present |
| Energy union with count-conserving rebin into same D | REQUIRED |
| Coverage-aware overlap mean + half-up integer rounding | REQUIRED |
| Separate acquisition mask and output provenance | REQUIRED |
| Jupyter notebook and standalone Dash | REQUIRED |
| JAX / GPU / auto-registration / arbitrary rotation | DEFER |
| SNR-weighted or exposure-normalized fusion | DEFER |
| Shared multi-user workspaces / collaboration | DEFER |

## 2. Architecture

```
src/xrf_mosaic/
  data/           # local/WebDAV listing + xrfraw format adapters
  processing/     # validation, energy-bin rebin, orientation, mosaic
  ui/             # build_app(), figures, callbacks, canvas interactions

tests/            # reference invariants + mocked HTTP / format E2E
examples/         # notebook entry point

docs/             # UI, IO contract and test plan
```

Boundary: server holds real cubes and credentials; browser gets only small
session IDs + downsampled 2D XRF maps / spectra and transformations.

## 3. Milestones, gates and evidence

### M0 — Read-only audit and contract freeze

- Verify availability / version / licenses / public API of xrfraw and
  dash-xrf-visualizer (especially data Dataset signature, masks, calibrated
  spectral line catalogue, output formats, OME/FITS metadata). Examine
  relevant CHerakoi layout but avoid importing its application.
- Read source data metadata if user provides real samples; don't load giant
  files. Verify actual file energy axes, mask interpretation and spatial
  resolution consistency.
- Produce KEEP / ADAPT / ADD / DEFER audit and revise the M1–M5 plan with
  testable gates. Present plan and wait for approval.

### M1 — Input discovery, read, and validation

- Local path + WebDAV PROPFIND Depth:1 with optional authentication; secure
  session-bound credentials and listing, bounded download, clear errors.
- All four file readers with a **single** internal `(Y,X,D), mask, m/q`
  representation, leveraging xrfraw. Test metadata and channel shape for each
  format; two independently sourced real files when provided.
- Gate: listing does not read cube bytes; selected files open correctly or
  emit explainable errors; malformed inputs fail safely.

### M2 — Calibration and spectral harmonization

- Per-file calibration from metadata or reference pairs (2 exact, >=3 OLS);
  dynamic validity and format-specific metadata provenance.
- Bin-edge union -> D-bin grid -> float64 fraction-overlap rebin; warning
  when union implies substantial spectral bin widening.
- Gate: numerical golden tests and reference fits; calibration edits trigger
  all dependent cache invalidations. Zero invented parameters.

### M3 — Streaming mosaic engine

- Exact spatial transforms and acquisition-mask propagation; sparse union
  bounding box and coverage matrix; mean and half-up as specified.
- Keep `processing/` reference as golden algorithm; implement bounded chunked
  processing for large data and compare parity on synthetic fixtures.
- Gate: order-independent result, correct coverage 0/1/N, geometry test set,
  peak-RSS measurements and explicit cap checks.

### M4 — Dash + Jupyter UI

- Four vertical responsive sections, one row per loaded cube; source list,
  spectra, calibration validity + line selector, canvas with per-tile moves,
  90-degree rotations and flips, legend, undo/reset, zoom, opacity.
- Gate: callback unit tests and browser run (at least 8 draggable tiles),
  notebook `build_app().run(jupyter_mode="inline", ...)`, no credentials in
  client serialized callback state. Don't call current prototype a working UI.

### M5 — Multi-format export + deploy

- Native `xrfraw` writer or documented thin adapters for four output formats;
  output mask, energy axis, provenance, coverage storage policy.
- Atomic write and no silent overwrite; re-open every written output and
  compare actual counts, shape, mask, energy and metadata with reference.
- uv / pip / Jupyter / Docker / WSLC / Apptainer recipes documented and
  verified separately (host, command, output). CI tests Python 3.12/3.13.
- Gate: sample-artwork stitching evaluated against manually checked expected
  positions; real source files and memory benchmark reported. No PyPI publish
  without a separate approval.

## 4. Explicit risk register

- **Energy information loss:** redistribution assumes a uniform within-bin
  photon distribution. Expanding grid to union with fixed D loses resolution
  when source ranges differ. It preserves totals, not peak shapes exactly.
- **Mask ambiguity:** unmeasured pixels may contain zeros and are not
  synonymous with measured spectra having all zeros.
- **Multiuser state:** Dash servers must not share a mutable global cube or
  credentials; use bounded, session-private state.
- **Large files:** first reference algorithm holds arrays in RAM; don't use
  it as the final production exporter for gigabyte-scale mosaics.
- **Format mismatch:** xrfraw API publicly documents writer and some readers,
  but exact Dataset semantics and coverage serialization require verification.
- **Acquisition physics:** averaging raw counts with unequal live times can be
  biased; user selected equal-weight mean for MVP, but record a warning.

## 5. Out of scope until explicitly approved

Automatic image registration, subpixel transforms, continuous rotations,
physical-coordinate mapping with unequal pixel pitches, detector response
matching, background subtraction, spectral deconvolution, GPU acceleration,
and adding API endpoints that accept arbitrary remote URL fetches.
