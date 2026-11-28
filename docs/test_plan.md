# Test plan and acceptance matrix

**Executed now:** `tests/test_calibration.py`, `test_geometry.py`,
`test_spectral_mosaic.py`, `test_sources.py`, smoke. This is a synthetic
NumPy reference, not verification of the xrfraw converters or browser.

## Test layers

| ID | Acceptance criterion | Example / assertion | State |
| --- | --- | --- | --- |
| T01 | `(Y,X,D)` orientation correct | asymmetric 2x3 tile rotated by 90,180,270 | implemented |
| T02 | both flip axes after rotation | compare explicit expected matrices | implemented |
| T03 | negative offsets and union bbox | origin (-2,-1), gaps have coverage 0 | implemented |
| T04 | measured zero counts vs no measurement | masked 0 + 101 -> 51 for 0.5-up; false-mask 1000 ignored | implemented |
| T05 | order independence | two input orders -> identical counts, mask and coverage | implemented |
| T06 | calibration validity | reject m<=0 and nonfinite q | implemented |
| T07 | spectral split conserves total | [2,6] over [0,1,2] -> [1,4,3] over [0,.5,1.5,2] | implemented |
| T08 | bin merging conserves total | [5,7,9,11] -> [12,20] | implemented |
| T09 | energy grids differ but depth D same | A [0,1,2], B [0,2,4], D=2: output edges [0,2,4] | implemented |
| T10 | no truncation of energy range | reject target that crops source edges | implemented |
| T11 | overflow, invalid input, memory budget | deterministic exceptions | partial |
| T12 | directory fetch does not open files | nonrecursive listing; symlink exclusion; invalid extensions | implemented |
| T13 | local reader all formats | shape, dtypes, calibration and mask from real files | M1 pending |
| T14 | WebDAV listing incl auth | mocked PROPFIND, bad XML, redirects, HTTPS/SSRF limits | M1 pending |
| T15 | metadata-based m/q + reference fitting | 2-point exact, >=3 OLS, malformed refs | implemented (metadata m/q via M1 reader tests; fitting in `test_calibration_fit.py`) |
| T16 | preview line integration | keV window and shifted reference spectral lines | helper `line_channel_range` implemented + tested; UI preview M4 pending |
| T17 | draggable alignment | 8+ distinct tiles, keyboard nudges, rotations, flips and zoom | M4 pending |
| T18 | Jupyter inline mode | notebook build_app() and Dash smoke | M4 pending |
| T19 | four-format writer round trip | counts, mask, target energies, dimensions, provenance, coverage policy | M5 pending |
| T20 | shared-source safety | two sessions isolation, secret exclusion, no overwrite, cap | M5 pending |
| T21 | streaming parity | chunked and in-memory algorithms identical on synthetic data | M3 pending |
| T22 | real-world multi-tile validation | manually validated aligned artwork scans | data pending |

## Additional geometric corner cases

- A non-square source tile can be rotated to switch output H/W; first/last
  pixels and mask positions are compared with an explicit golden reference.
- Flips after rotation (and composition order) must be independent of the
  location/offset of an image in the canvas.
- N=1, N=2, N=8, N>8; sparse disjoint tiles; 100% overlap; uncovered holes;
  a fully false mask; valid measured zeros.
- When an input tile changes offset by 1, the resulting mosaic changes by
  exactly 1 pixel on that axis. No silent interpolation.

## Energy precision and scientific caveats

- Source histogram total before and after conservative rebin agrees to
  floating precision (`rtol`/`atol` scaled to input magnitude).
- An arbitrary source range and a target-bin boundary that clips a source
  bin must redistribute the fractional count correctly.
- Union grid with nonidentical m/q and identical depth preserves every
  source's total prior to mean/round, but integer final sum may differ.
- Verify `round-half-up` at 0.5, 1.5, 2.5 and values adjacent to these.
- Test `uint32` overflow is rejected, not wrapped; large uint32 counts
  still convert to float64 safely.
- No calibration: `Align maps` stays disabled; no invented q/m.
- Different pixel pitch: fail fast with actionable error if known from
  metadata; equal pitch is an explicit MVP assumption otherwise.
- Exposures differ: add warning, no silent normalization.

## Performance gate (before M5)

On representative samples report input tile sizes, number of pixels, depth,
peak RSS, processing time, disk output size. Only adopt a chunked writer after
functional parity against the reference algorithm. Browser should receive
only downsampled 2D preview and small state. The current `merge_tiles` is
not appropriate for multi-GB in-memory inputs.

## Commands

```bash
# Current scientific smoke suite; works without Dash, xrfraw or network:
PYTHONPATH=src python -m pytest -q tests/

# After dependency installation:
uv sync
uv run python -m pytest -q
```

Status convention: PASS only if actually run, SKIP if dependency/hardware is
missing, UNVERIFIED if not run. Never present synthetic PASS as file-format
integration verification.
