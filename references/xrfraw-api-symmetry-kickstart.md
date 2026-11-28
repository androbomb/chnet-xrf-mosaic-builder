# Kickstart — xrf-raw-converter: symmetric read/write API (prompt for the coding agent)

Project root: `/workspace/exchange/xrf-raw-converter` (public, MIT, Python 3.12,
`src/xrfraw/`, tests in `tests/`). Read `AGENTS.md`, `README.md` and
`src/xrfraw/io.py` before touching anything. Do not fabricate APIs: everything
below was verified against the 0.1.4 source.

## Why

The public API is asymmetric:

- READ: `read_raw` (Fi raw text), `read_ome`, `read_fits` are exported at
  top level (`src/xrfraw/__init__.py:20-21`) — but there is **no public reader
  for NPZ or HDF5**, the two formats this package itself writes.
- WRITE: `write_dataset(ds, path, fmt=...)` (in `src/xrfraw/io.py:57`) dispatches
  all four formats, but the NPZ branch (`io.py:92-98`) and the H5 branch
  (`io.py:76-82`) are anonymous code inside `write_dataset`, while OME and FITS
  have named per-format writers: `ome.write_ome` (`ome.py:85`),
  `fits.write_fits` (`fits.py:47`). `write_dataset` is also **not** in
  `__all__` — today it is only importable as `from xrfraw.io import write_dataset`
  (a workaround the README documents at line 70).

Goal: every format gets a named reader and a named writer, all exported at
top level, mirroring the existing `read_ome`/`write_ome` and
`read_fits`/`write_fits` pattern.

## Changes (smallest complete set)

1. `src/xrfraw/io.py` (or a new module if you prefer, but io.py is fine — the
   npz/h5 code is a few lines each):
   - `write_npz(ds, path, compress=4, overwrite=False) -> Path`
   - `write_h5(ds, path, compress=4, overwrite=False) -> Path`
     Lift the existing branches out of `write_dataset`; `write_dataset`
     delegates to the four named writers. Keep atomic temp-file + rename and
     no-silent-overwrite semantics exactly as they are (delegation keeps them
     for free).
   - `read_npz(path) -> Dataset`
   - `read_h5(path) -> Dataset`
     Invert exactly what `_arrays`/`_attrs` (io.py:21-54) write:
     - NPZ keys: `img`, `channel`, `x_axis`, `y_axis`, `mask`,
       `energy_axis` (only when calibrated), `attrs` (JSON string).
     - H5: same names as root-level datasets + same root attrs.
     - Rebuild metadata with `json.loads(attrs["metadata_json"])` (exact
       round-trip), `energy` from `energy_axis`, `calibration_m`/`q` from the
       `calibration_m`/`calibration_q` attrs, `calibrated=True` iff
       `energy_axis` is present; `n_events` from the attr. Missing keys ->
       raise `ValueError` naming the key (no silent defaults).
   - `Dataset` constructor reference: `src/xrfraw/dataset.py:12-31`.
2. `src/xrfraw/__init__.py`: import + add to `__all__`: `write_dataset`,
   `write_npz`, `write_h5`, `read_npz`, `read_h5`. (Keep existing names/imports
   untouched; the fallback `__version__` on line 12 is bumped only by the
   maintainer, not by this change.)
3. `README.md` API section: replace the
   `from xrfraw.io import write_dataset` workaround line with
   `from xrfraw import write_dataset, write_npz, write_h5, read_npz, read_h5`
   (or whatever shape the final API takes) and one line per new function,
   same density as the existing lines.
4. Tests in `tests/test_io.py` (extend the existing file, reuse
   `_synthetic.py` fixtures and the round-trip style already there):
   - `write_npz` + `read_npz` round-trip: calibrated (with rebin) and
     uncalibrated — arrays equal, mask equal, energy equal, metadata dict
     equal, `source_file`/`n_events` preserved.
   - Same for `write_h5` + `read_h5`.
   - `from xrfraw import write_dataset, write_npz, write_h5, read_npz, read_h5`
     imports cleanly.
   - `read_npz` on a file missing a required key raises `ValueError` naming
     the key.
   - The whole existing suite still passes unchanged (no behavior change to
     `write_dataset`, `convert_file`, CLI or UI).

## Constraints

- No version bump, no PyPI/TestPyPI release, no tag — the maintainer does that.
- No new dependencies (numpy + h5py are already used by io.py).
- No CLI change (`xrfraw --format` already accepts all four formats).
- Public repo, MIT: keep code style consistent with the file (short docstrings,
  Italian comments are fine).
- Do not touch `xrf_mosaic` / any other repository.

## Definition of done

`python -m pytest -q tests/` fully green, README example imports work verbatim,
and the API reads as: `read_raw/read_ome/read_fits/read_npz/read_h5` on the
read side, `write_dataset` + per-format `write_ome/write_fits/write_npz/write_h5`
on the write side, all importable from `xrfraw`.