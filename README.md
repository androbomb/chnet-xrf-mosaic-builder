# MA-XRF Mosaic Builder

Web tool (Python / Dash) to rebuild a single MA-XRF `(H,W,D)` cube from N
partial scans: load tiles from local directories or WebDAV, calibrate the
energy axis (m/q or reference points), align tiles by dragging on a canvas
(integer-pixel translations, 90° rotations, flips), merge with
count-conserving energy rebin and masked overlap means, and export the
mosaic as NPZ, HDF5, OME-TIFF or FITS through `xrfraw.write_dataset`.

**Status:** v0.1.0 (2026-12-02) — complete four-stage app, 128 tests +
browser E2E. Published on PyPI as [`xrf-mosaic`](https://pypi.org/project/xrf-mosaic/).
See `docs/operational_plan.md` and `docs/to_do.md` for the milestone history
and `example.ipynb` for a self-contained walkthrough.

## Install

```bash
pip install xrf-mosaic                # core
pip install "xrf-mosaic[webdav]"      # + WebDAV data source (requests)
```

From a repository checkout (development):

```bash
uv sync                              # core (numpy, dash, xrfraw[fits], ...)
uv sync --extra webdav               # + requests for WebDAV fetch
uv run python -m pytest -q tests/    # full suite
```

Optional Jupyter kernel (used by `example.ipynb`):

```bash
python -m ipykernel install --user --name xrf-mosaic \
    --display-name "Python (xrf-mosaic)"
```

## Run the app

```bash
xrf-mosaic                           # serves the UI on 0.0.0.0:8765
```

Equivalently: `python -m xrf_mosaic` (or `uv run xrf-mosaic` in a uv project).
Or from a Jupyter notebook:

```python
from xrf_mosaic.ui import build_app
app = build_app()
app.run(jupyter_mode="inline", debug=False, jupyter_height=1000)
```

## Workflow (four stages)

1. **Data access** — point at a local directory (server filesystem path) or
   a WebDAV URL (PROPFIND Depth:1, credentials stay server-side). The app
   lists supported files with metadata only; nothing is downloaded yet.
2. **Open selected data** — pick the cubes to open. WebDAV files stream to a
   server temp dir; per-file errors are listed without aborting the batch.
3. **Calibration** — per-tile m/q read from the file metadata when present,
   otherwise fit from two+ reference points (channel, keV) or type them in;
   the full-field spectrum updates live.
4. **Alignment** — drag tiles with the mouse (or arrow keys / Shift=10 px),
   rotate/flip, toggle visibility, choose a preview line window; positions
   commit in integer pixels. Initial layout is a visual cascade, not
   registration — place tiles exactly.
5. **Export** — choose the output format (NPZ / HDF5 / OME-TIFF / FITS,
   fits written as float32) and destination path; the mosaic is written with
   full provenance metadata and read back for verification
   (`counts_exact`, `energy`, `mask`, `total_counts`).

### Accepted input formats

- xrfraw-format cubes: NPZ, HDF5, OME-TIFF, FITS (via `xrfraw` readers);
- legacy img-only NPZ / HDF5 (pre-converter scans) via the bundled
  `load_cube`, calibration done in stage 3.

All paths refer to the **Python server's** filesystem; browsers cannot read
local directories directly.

## Python API

```python
import numpy as np
from xrf_mosaic.data import load_cube, list_directory, discover_local
from xrf_mosaic.processing import Tile, merge_tiles, fit_calibration
from xrf_mosaic.ui import build_app, logic

cube = load_cube("scan_area1.npz")           # XrfCube: array (Y,X,D), energy, mask, m/q
tiles = [logic.open_tile(c) for c in (cube,)]  # or build Tile(...) directly

a = Tile(counts=np.ones((2, 3, 4), np.uint32), mask=np.ones((2, 3), bool),
         m=0.01, q=0.005, x=0, y=0)
b = Tile(counts=np.ones((2, 3, 4), np.uint32) * 3, mask=np.ones((2, 3), bool),
         m=0.01, q=0.005, x=1, y=0, rot90=1)
result = merge_tiles([a, b])                 # counts, coverage, origin_xy
```

`logic` (in `xrf_mosaic.ui.logic`) holds the pure, browser-free stage
functions used by the UI — the same code path unit-tested without Dash.

## Repository map

| File / directory | Meaning |
| --- | --- |
| `docs/AGENTS.md` | Coding-agent rules, constraints and scientific invariants |
| `docs/operational_plan.md` | M0–M5 roadmap and acceptance criteria |
| `docs/scientific_notes.md` | Geometry, calibration, conservative rebin, overlap maths |
| `docs/to_do.md` / `docs/timeline.md` | Live task and decision log |
| `docs/data_contract.md` | Format adapters, WebDAV, masks, writer policy |
| `docs/ui_spec.md` | Four-stage UI/UX and interaction states |
| `docs/test_plan.md` | Test inventory (T-numbers) |
| `example.ipynb` | Self-contained walkthrough (synthetic tiles) |
| `src/xrf_mosaic/data/` | `load_cube` (4 formats + legacy), WebDAV client, line catalogue |
| `src/xrf_mosaic/processing/` | `Tile`/`merge_tiles`, calibration fit, conservative rebin |
| `src/xrf_mosaic/ui/` | Dash app, pure stage logic, PNG previews, server-side sessions |
| `tests/` | 128 tests: readers, WebDAV, calibration, geometry, UI, credentials, E2E logic |
| `deploy/` | Deployment notes (pip/PyPI, uv, Docker, Apptainer, WSLC) |
| `test_data/` | Local measurement data (gitignored) |

## Reference projects

- [chnet-xrf-raw-data-converter](https://github.com/androbomb/chnet-xrf-raw-data-converter):
  `xrfraw` 0.1.5 — shared `(Y,X,D)` format, readers (`read_npz`, `read_h5`,
  `read_ome`, `read_fits`, `read_infer_type`) and writers
  (`write_dataset`, `write_npz`, `write_h5`, `write_ome`, `write_fits`).
- [dash-xrf-visualizer](https://github.com/androbomb/dash-xrf-visualizer):
  single-cube viewer; source of the line catalogue and reference-point
  calibration pattern.

No measurement data or credentials are bundled; `test_data/` is gitignored.
Credentials (WebDAV) live only in a server-side session store
(`secrets.token_urlsafe` tokens, TTL 3600 s) and never reach the browser.

## License

MIT — see [LICENSE](LICENSE). Citation: see [CITATION.cff](CITATION.cff).