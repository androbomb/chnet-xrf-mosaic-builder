# Data access, schema and output contract

**Status:** plan. Discovery `discover_local` and the four-format reader
(`data/readers.py`, vendored from dash-xrf-visualizer) are implemented and
tested (M1). WebDAV access (`data/webdav.py`, mocked-HTTP tests) is
implemented (M1). Export/cross-format compatibility verification remains
M5 work.

## Inputs

One or more `.npz`, `.h5`/`.hdf5`, `.ome.tif`/`.ome.tiff`, `.fits`/`.fit` files.
Do NOT infer an OME cube from arbitrary `.tif`; inspect header after selection.
`Fetch data` lists names + optional listing metadata only and defaults all
eligible checkboxes to selected. No large array decoding or network download
until `Open selected data`. A server-side path refers to the Dash host.

WebDAV must implement `PROPFIND Depth: 1` with bounded XML parse, safe URL
resolution and optional HTTP Basic / app-token authentication, with HTTPS and
redirect/SSRF checks. A public ownCloud share link may require a separate
WebDAV endpoint or a different listing mechanism. Do not assume a shared URL
always supports PROPFIND. Do not store passwords in JSON, logs or browser
stores. Add WebDAV tests using mocked HTTP responses, including 401/403,
malformed XML, relative hrefs, redirects, timeout and empty folder.

## Logical input model

```
counts       : (Y,X,D) nonnegative numeric, normally uint32
mask         : (Y,X) Boolean measured-pixel mask
energy       : (D,) keV centres, when calibrated
m, q         : float in E[k]=m*k+q (keV), when calibrated
spatial_axes : x/y pixel positions; same pixel pitch across tiles (MVP)
metadata     : original and normalized provenance, no secrets
```

xrfraw 0.1.4 publishes `read_ome(path)` and `read_fits(path)` at top level;
`write_dataset` is NOT top-level — import it as
`from xrfraw.io import write_dataset` (fmt: h5/npz/ome/fits, atomic, no
implicit overwrite). Publicly documented NPZ/HDF5 schemas use `img`,
`energy_axis` (when calibrated), `attrs`/`metadata_json`, and HDF5 `img`.
Verified M1 constraints:
- OME and FITS writers REQUIRE `metadata["grid"]` = `x_min/x_step/y_min/y_step`
  and `metadata["units"]` = `{"x": ..., "y": ...}`; h5/npz writers do not.
- The FITS writer downcasts float64 → float32 (FITS has no 64-bit float);
  float64 mosaics exported as .fits lose precision — state this in the UI
  when selecting .fits output.
- Legacy NPZ cubes may be float32; `load_cube` converts integer dtypes to
  float64 (exact) and passes floating dtypes through unchanged, so a float32
  input stays float32 until the M5 writer picks the output dtype.
- NPZ energy vector is read from key `energy_axis` (preferred) or `energy`.
**do not invent internal APIs or constructors**. If a format is not readable
with the upstream public API, implement only a small reader consistent with
its documented schema. FITS requires xrfraw `[fits]` / astropy; optional
extras dependency is specified for the eventual four-format installation.

**Important:** a calibrated xrfraw Dataset generally carries `m,q` as
attachments while keeping ADC counts unchanged. Here the mosaic output
actually has new spectral bin counts after physical rebinning. Mark this
explicitly in provenance, do not mislabel its channels as untouched ADC.

## Mosaic output

- `counts`: `(H_f,W_f,D)` uint32 (reject overflow and no implicit wrap).
- `mask`: `(H_f,W_f)` bool.
- `energy_axis`: `(D,)` common target-bin centres (keV).
- `m_f`: `energy_axis[1]-energy_axis[0]` (for D>1; for D=1 use edge width).
- `q_f`: `energy_axis[0]`.
- `coverage`: `(H_f,W_f)` number of measured source tiles contributing.
- `origin_xy`: original minimum global pixel coordinates; coordinate system
  is in transformed aligned tile pixels, not physical millimetres by default.
- `provenance`: per-input identifier, original format, hashes when feasible,
  original m/q, user m/q overrides and reference fit, spatial transform,
  source energy edges, grid harmonization algorithm, equal-pixel assumption,
  overlap policy `unweighted_mean`, rounding `half_up`, tool version.
- Output format selection `ome` (default), `npz`, `h5`, `fits`.

**Potential interoperability conflict to resolve in M5:** Upstream xrfraw may
not support `coverage` and `origin_xy` as native structured datasets in every
format. The minimum contract is `counts/mask/energy` + serialized metadata;
coverage may be stored as a provenance auxiliary image if format allows or
in a sidecar with a clearly documented policy. Do not claim round-trip until
unit tests actually compare them. The exported cube's WCS/OME dimensions
must match logical `(Y,X,D)` even if physical container stores other order.

Project save/restore is a separate JSON manifest: only file locations,
checksums when available, numerical m/q values, reference selections,
transforms and output options. Never embed image pixels, authentication tokens
or plaintext secrets. Manifest restores should re-validate source data.

## Output safety and resource estimates

Bound output dimensions and total bytes before allocation. Warn if result
larger than memory limits; implement chunked write with supported backend APIs
before production-size runs. Target output commit: temporary file in the
same destination filesystem, fsync if appropriate, atomic rename on success;
no implicit overwrite. Report warnings and verification errors in UI.
