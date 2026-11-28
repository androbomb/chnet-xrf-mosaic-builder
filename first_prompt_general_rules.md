# Compact agent rules — MA-XRF Mosaic Builder

- Root: use the current repository root, verify with pwd/stat; user-provided
  data paths are inputs, never hardcoded into code or committed.
- Read AGENTS.md, scientific_notes.md and docs/* before touching code.
- M0 is a read-only audit of the three reference repositories and current
  xrfraw public Dataset/read/write APIs; propose a plan and wait for approval.
- User-confirmed geometry: pixel translations + 90-degree rotations + X/Y
  flips only; equal spatial pitch; negative global offsets allowed.
- N source cubes (Y_i,X_i,D), mask (Y_i,X_i), energy E_i[k]=m_i*k+q_i.
- Common target spectrum: union of source energy **bin edges**, exactly D
  bins, overlap-fraction redistribution in float64 (count conserving), then
  coverage-aware unweighted mean, final integer half-up and uint32 check.
- UI: four stacked/collapsible sections 1) local/WebDAV fetch 2) selected
  files 3) N map/spectrum/calibration rows 4) alignment with characteristic
  line selection, transformations, OME-TIFF default export.
- Dash dbc DARKLY + INFN #4196B4, Jupyter inline; no inherited 5/7 columns.
- Pure NumPy numerical reference, no mandatory JAX/GPU.
- Reuse xrfraw (>=0.1.4), verify upstream APIs; no runtime dependency on
  CHerakoi or entire xrf_visualizer app unless justified.
- Avoid untrusted remote file/network targets and sharing credentials with
  browser; WebDAV username/password optional; listing does not open cubes.
- Tests at every milestone, with explicit executed vs pending results.
- No production-size full-array allocations: implement bounded streaming
  writer after reference behavior is proven.
- No publish/push/delete of reference code without explicit permission.
- End with exact test output, unresolved risks, next milestone and status.
