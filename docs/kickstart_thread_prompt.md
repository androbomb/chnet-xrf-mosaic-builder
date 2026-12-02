# Kickstart prompt — paste directly into your coding agent

Edit only `«PROJECT_ROOT»`; if it is the current working directory, replace
`«PROJECT_ROOT»` with the actual path. Paths to sample data or local checkouts
are optional: the agent must report missing references rather than inventing
them. This prompt asks **first for M0** and, after user approval, for M1-M5.

---

```text
I want to build MA-XRF Mosaic Builder, a new Dash/Jupyter application
based on this repository's template.

Working directory: «PROJECT_ROOT». Verify it with pwd/ls/stat first.
Read AGENTS.md, operational_plan.md, scientific_notes.md in full,
docs/data_contract.md, docs/ui_spec.md, docs/test_plan.md, README.md,
to_do.md and timeline.md. DO NOT treat the scaffold code as a finished app.

Scientific goal: from N MA-XRF cubes (Y_i,X_i,D), spatially different but
with the same D, reconstruct a single cube (Y_f,X_f,D). The allowed
transforms are integer translations, 0/90/180/270 rotations and X/Y
flips; equal spatial resolution. The calibrations E_i[k]=m_i*k+q_i may
differ. Harmonize the spectra with count-conserving energy rebinning for
bin overlap on a D-bin target grid covering the UNION of the intervals.
Keep an acquisition mask separate from the counts. In unmeasured areas
output 0; in areas with 1 map use the count; in overlaps use the
arithmetic mean over only the maps that measured that pixel,
with final half-up rounding to integer and overflow checks.

UI: same style as dash-xrf-visualizer (dbc DARKLY, #4196B4), usable in
Jupyter, four vertical/collapsible sections:
(1) local path or WebDAV directory with optional username/password,
    Fetch data with ONLY a metadata listing of compatible files;
(2) checklist of files initially all selected, Open selected data;
(3) per cube: total map | total spectrum | m/q and reference
    selection for calibration, All calibrated: True/False badge updated,
    Align maps active only if all calibrations are valid;
(4) large canvas with movement/rotation/flip of individual maps, XRF
    characteristic line selector + energy window in keV, opacity, reset,
    output NPZ/H5/OME-TIFF/FITS (default OME-TIFF), Generate single
    MA-XRF button. N must be arbitrary: do not hardcode 4 tiles in the canvas.

Data format: (Y,X,D) in .npz, .h5, .ome.tif[f], .fits.
Prefer the chnet-xrf-raw-data-converter (xrfraw >=0.1.4) APIs for
read/write and the verified dash-xrf-visualizer components for
XRF lines and reference-point calibration. CHerakoi is only a UX reference.
Do not duplicate parsers/serializers without a verified reason. No
mandatory JAX. The cubes stay server-side: transfer to the browser only
2D previews. Security: WebDAV credentials never in dcc.Store/client storage,
logs or manifests; verify HTTPS/redirect/SSRF and download/directory limits.

Public references:
- https://github.com/androbomb/dash-xrf-visualizer
- https://github.com/androbomb/chnet-xrf-raw-data-converter
- https://github.com/cherakoi/cherakoi.github.io

The files in src/xrf_mosaic/processing/ and the current tests constitute
the numerical reference for small cubes, NOT the final streaming writer.
Read them and fix only problems demonstrable by the tests.

M0, for now READ-ONLY AUDIT ONLY:
1. Examine the public APIs and, if accessible, the sources of the 3 projects;
   produce KEEP/ADAPT/ADD/DEFER and verify license and version compatibility.
2. Specify a minimal adapter to xrfraw Datasets and the 4 formats, with
   m/q/mask metadata; explicitly report any unverifiable APIs.
3. Evaluate the canvas interaction (Plotly or minimal JS, justify), the
   multiuser session schema and the chunked writer strategy.
4. Check the scientific invariants, the synthetic tests and the ambiguous
   aspects of the real files (if only metadata/small samples are present).
5. Propose an M1-M5 plan with files, changes, tests, acceptance criteria,
   resource management and risks. Update the plan only after my approval.

When you have presented M0, STOP and show me the plan. After my go-ahead,
implement milestone by milestone, keep to_do/timeline updated and run real tests.
No PyPI publication, no remote push, no deletion of the references
without my explicit authorization.
```
