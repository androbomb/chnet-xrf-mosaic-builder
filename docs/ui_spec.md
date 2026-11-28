# UI contract — Dash + Jupyter

Visual reference: `dash-xrf-visualizer` (DARKLY, INFN blue #4196B4);
scientific component inspiration: `CHerakoi` and xrfraw. Do not transplant
old fixed 5:7 columns. Primary UI is vertical, responsive, collapsible in
four stages, with inline notebook height suggested >= 1000 px.

## 1. Data sources

Choose either a server-visible local path or a WebDAV directory URL.
Optional WebDAV username and password/app-token controls with tooltips. If
using publicly shared files, explain how the share link differs from a WebDAV
collection URL. `Fetch data`: list eligible filenames only; show spinner,
errors, count and no-results state. Do not leak credentials to client state.

## 2. Select datasets

Show a responsive checklist/table with all supported files selected by
default. Include filename, format, remote/local size (if available) and an
optional status. User can uncheck any subset, `Open selected data` loads only
selected items and validates data/metadata. Filename scan NEVER opens cubes.
If one load fails, show file-specific errors and do not silently drop it.

## 3. Energy calibration

N responsive rows each with [40% total-XRF map] [35% total spectrum]
[25% calibration controls], adjustable with viewport. For each tile:
- Current metadata m/q in text fields, editable; pending/valid/invalid state.
- Optional XY reference list `(ADC_peak, E_keV)` and Apply calibration;
  2 refs -> exact line; >=3 -> linear regression + fit residual display.
- Spectrum x-axis follows calibration, map is total counts (all channels).
- Spectral plots are read-only except reference selection (no generic ROI
  linked-selection mechanics required).
- Global live badge `All calibrated: True/False`; `Align maps` to right only
  when all m/q valid. Show separate `Energy-grid harmonization: ready/error`
  state as necessary; no false green during asynchronous computation.

## 4. Alignment and export

A resizable large workspace, not limited to four files. Keep imagery as
server-rendered 2D tiles (integrated XRF windows, no raw cubes sent to client).
Allow each tile to be selected and dragged with snapping to integer pixels,
rotated by 90-degree steps and mirrored X/Y, with optional numeric dx/dy,
opacity slider, show/hide and reset. Show grid and origin, relative offsets,
optional side panel of tile transforms. Resizable canvas zoom affects only
presentation. Keyboard nudges 1 pixel per press; do not assume canvas drag
updates Dash state without event tests.

Top controls: element-line dropdown (`Pb Lα`, `Cu Kα`, etc.) from the verified
line catalogue used by dash-xrf-visualizer, plus explicit integration width
or `[E_low,E_high]` keV. For previews integrate fractional boundary bins or
explicit documented selectable bin rule. Update preview on line/window change,
not source spectra or offsets. RGB overlay is not a requirement.

Footer: output format selector (default OME-TIFF), output destination/name
(server-side), `Generate single MA-XRF`; show preflight dimensions, estimated
memory/disk, number of overlapping/uncovered pixels, warnings for disparate
energy bin widths, progress, result and per-format verification. Do not
expose arbitrary server write paths in untrusted multiuser deployments.

## State and testing

Use server-side session state per user (data access, loaded cubes, credentials
and transforms); client stores contain **only** non-secret small identifiers
and rendering configuration. Invalidate cached previews after calibration
changes or file re-selection. Avoid callback cycles and drag/zoom feedback
loops. Test core callback transformations without a live browser, then use
browser tests for canvas interactions, file selection, and notebook embedding.

Current `src/xrf_mosaic/ui/app.py` is a **visual skeleton only**: no operative
callbacks. All four action buttons are disabled by design until milestones.
