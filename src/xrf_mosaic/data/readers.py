"""Four-format cube readers for MA-XRF mosaicing (M1).

Vendored and trimmed from ``xrf_visualizer.data`` of dash-xrf-visualizer
(MIT, (c) 2026 Alessandro Bombini): same schema validation and the
pre-materialization expanded-size budget, with the public-URL download and
in-memory-bytes paths removed (this app fetches remote data via WebDAV,
see :mod:`xrf_mosaic.data.webdav`).

Contract (see docs/data_contract.md):
- cube: 3-D counts array, shape (Y, X, D), channels last, stored as-is
  (no implicit keV conversion: an uncalibrated cube stays on the ADC axis);
  integer dtypes are converted to float64 at load (exact for int32/uint32)
- .h5/.hdf5 and .npy: top-level ``img`` dataset/array only
- .npz: key ``img`` plus an optional ``energy``/``energy_axis`` vector (keV)
- .ome.tif[f] / .fits / .fit: read through the public xrfraw API
- readers never import Dash
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
import warnings

import h5py
import numpy as np

__all__ = [
    "MAX_CUBE_BYTES",
    "XrfCube",
    "load_cube",
    "to_tile",
    "validate_cube_array",
]


@dataclass(frozen=True)
class XrfCube:
    """One loaded measurement cube: (Y,X,D) counts + metadata."""

    path: Path
    array: np.ndarray          # (Y, X, D), float64 (integer counts converted at load)
    energy: np.ndarray | None  # (D,) float64 keV, or None = channel (ADC) axis
    mask: np.ndarray | None    # (Y, X) bool, True = acquired; None = file carries none
    channel: np.ndarray | None = None
    x_axis: np.ndarray | None = None
    y_axis: np.ndarray | None = None
    metadata: dict | None = None
    calibration_m: float | None = None
    calibration_q: float | None = None


def validate_cube_array(arr: np.ndarray, label: str) -> np.ndarray:
    """3-D counts cube with strictly positive axes; ValueError otherwise.

    Integer dtypes are converted to float64 (exact for every int32/uint32
    value); floating arrays pass through untouched. Shape is checked before
    anything indexed by shape, so a scalar 'img' fails with ValueError.
    """
    if arr.ndim != 3:
        raise ValueError(f"{label}: expected a 3-D array (Y, X, D), got shape {arr.shape}")
    if any(size == 0 for size in arr.shape):
        raise ValueError(f"{label}: all axes must be positive, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64)
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{label}: expected a floating or integer dtype (counts), got {arr.dtype}")
    return arr


def _validate_energy(energy: np.ndarray, n_channels: int, path: Path) -> np.ndarray:
    energy = np.asarray(energy, dtype=np.float64)
    if energy.ndim != 1 or energy.shape[0] != n_channels:
        raise ValueError(
            f"{path.name}: 'energy' must be a 1-D vector with one value per channel "
            f"({n_channels}), got shape {energy.shape}"
        )
    if not (np.all(np.isfinite(energy)) and np.all(np.diff(energy) > 0)):
        raise ValueError(f"{path.name}: 'energy' must be finite and strictly increasing")
    return energy


def _metadata_axis(metadata, n_channels, path):
    """Resolve only explicit energy or unambiguous uniform-rebin calibration."""
    cal = metadata.get("calibration") or metadata.get("known_calibration") or {}
    m = cal.get("m_rebinned", cal.get("m"))
    q = cal.get("q_rebinned", cal.get("q"))
    if m is None or q is None:
        return None, None, None
    m, q = float(m), float(q)
    if not np.isfinite([m, q]).all() or m <= 0:
        raise ValueError(f"{path.name}: invalid calibration metadata")
    axis = m * np.arange(n_channels, dtype=np.float64) + q
    return axis, m, q


def _adapt_xrfraw(ds, path, fmt, fits_header=None):
    """Adapt the converter's public Dataset without modifying its count data."""
    arr = validate_cube_array(np.asarray(ds.img), path.name)
    h, w, c = arr.shape
    energy = _validate_energy(ds.energy, c, path) if ds.energy is not None else None
    metadata = dict(ds.metadata)
    cal = metadata.get("calibration") or metadata.get("known_calibration") or {}
    m = getattr(ds, "calibration_m", None)
    q = getattr(ds, "calibration_q", None)
    if (m is None or q is None) and cal:
        m, q = cal.get("m_rebinned", cal.get("m")), cal.get("q_rebinned", cal.get("q"))
    if energy is None and m is not None and q is not None:
        energy, m, q = _metadata_axis(metadata, c, path)
    elif energy is not None:
        fit_m, fit_q = np.polyfit(np.arange(c, dtype=np.float64), energy, 1)
        linear = np.allclose(energy, fit_m * np.arange(c) + fit_q, rtol=1e-10, atol=1e-10)
        if m is not None and q is not None and not np.allclose(
                energy, float(m) * np.arange(c) + float(q), rtol=1e-8, atol=1e-8):
            warnings.warn(f"{path.name}: explicit energy axis disagrees with metadata calibration; "
                          "using the explicit axis", RuntimeWarning)
        if linear:
            m, q = float(fit_m), float(fit_q)
        else:
            m = q = None
    if fits_header:
        metadata["fits_header"] = fits_header
        if energy is not None and all(k in fits_header for k in ("CRVAL3", "CDELT3", "CRPIX3")):
            wcs = (float(fits_header["CRVAL3"])
                   + (np.arange(c) + 1 - float(fits_header["CRPIX3"]))
                   * float(fits_header["CDELT3"]))
            if not np.allclose(energy, wcs, rtol=1e-8, atol=1e-8):
                warnings.warn(f"{path.name}: FITS WCS disagrees with explicit energy axis; "
                              "using the explicit axis", RuntimeWarning)
    mask = np.asarray(ds.mask, dtype=bool)
    if mask.shape != (h, w):
        raise ValueError(f"{path.name}: acquisition mask must have shape {(h, w)}, got {mask.shape}")
    channel = np.asarray(ds.channel)
    if channel.shape != (c,):
        channel = np.arange(c, dtype=np.int64)
    metadata["source_format"] = fmt
    return XrfCube(path, arr, energy, mask, channel,
                   np.asarray(ds.x_axis, dtype=np.float64),
                   np.asarray(ds.y_axis, dtype=np.float64), metadata, m, q)


MAX_CUBE_BYTES = 1024 ** 3  # expanded-cube cap (bytes); default for all readers


def _npy_expanded_bytes(f) -> int:
    """Expanded byte count of an NPY stream, from its header only (no data read).

    Works on any binary file-like (plain file or a .npz member via ZipExtFile),
    so a cube whose header declares gigabytes (e.g. compressed zeros) is
    rejected before any allocation.
    """
    major, minor = np.lib.format.read_magic(f)
    read_header = (np.lib.format.read_array_header_2_0 if (major, minor) >= (2, 0)
                   else np.lib.format.read_array_header_1_0)
    shape, _fortran, dtype = read_header(f)
    return int(np.prod(shape, dtype=np.int64)) * dtype.itemsize


def _require_within_budget(expanded: int, name: str, max_bytes: int) -> None:
    if expanded > max_bytes:
        raise ValueError(
            f"{name}: expanded cube is ~{expanded // (1024 * 1024)} MB, exceeds "
            f"the {max_bytes // (1024 * 1024)} MB limit")


def _load_converter_file(p: Path, suffix: str, max_bytes: int) -> XrfCube:
    """Read converter-format files after a metadata-only expanded-size check."""
    if suffix in (".ome.tif", ".ome.tiff"):
        import tifffile
        with tifffile.TiffFile(p) as tf:
            if not tf.ome_metadata or not tf.series:
                raise ValueError(f"{p.name}: expected converter OME-TIFF with OME-XML")
            shape = tf.series[0].shape  # CYX for the converter schema
            dtype = tf.series[0].dtype
            if len(shape) != 3 or tf.series[0].axes != "CYX":
                raise ValueError(f"{p.name}: expected OME axes CYX, got {tf.series[0].axes}")
            _require_within_budget(int(np.prod(shape, dtype=np.int64)) * dtype.itemsize,
                                   p.name, max_bytes)
            ome_xml = tf.ome_metadata
        from xrfraw import read_ome
        ds = read_ome(p)
        metadata_extra = {"ome_xml": ome_xml}
        result = _adapt_xrfraw(ds, p, "OME-TIFF")
        result.metadata.update(metadata_extra)
        return result

    if suffix in (".fits", ".fit"):
        from astropy.io import fits
        with fits.open(p, memmap=True, do_not_scale_image_data=True) as hdul:
            header = hdul[0].header
            if int(header.get("NAXIS", 0)) != 3:
                raise ValueError(f"{p.name}: primary FITS HDU must be 3-D")
            shape = tuple(int(header[f"NAXIS{i}"]) for i in (3, 2, 1))
            bitpix = abs(int(header["BITPIX"]))
            _require_within_budget(int(np.prod(shape, dtype=np.int64)) * bitpix // 8,
                                   p.name, max_bytes)
            header_copy = {key: header[key] for key in header
                           if key not in ("COMMENT", "HISTORY")}
        from xrfraw import read_fits
        ds = read_fits(p)
        return _adapt_xrfraw(ds, p, "FITS", header_copy)
    raise ValueError(f"unsupported XRF file: {p.name}")


def load_cube(path: str | Path, max_bytes: int = MAX_CUBE_BYTES) -> XrfCube:
    """Load an XRF cube from .h5/.hdf5, .npz or .npy (key/dataset ``img``),
    .ome.tif[f] or .fits/.fit (converter formats, via xrfraw).

    The expanded cube must fit ``max_bytes`` (default MAX_CUBE_BYTES); the
    check runs on file metadata before any array is materialized, so a tiny
    file that expands huge is rejected without allocating it.
    """
    p = Path(path)
    lower_name = p.name.lower()
    suffix = next((ext for ext in (".ome.tiff", ".ome.tif", ".hdf5", ".h5", ".npz",
                                   ".npy", ".fits", ".fit") if lower_name.endswith(ext)), "")

    if suffix in (".ome.tif", ".ome.tiff", ".fits", ".fit"):
        return _load_converter_file(p, suffix, max_bytes)

    if suffix == ".npz":
        with zipfile.ZipFile(p) as zf:
            if "img.npy" not in zf.namelist():
                raise ValueError(f"{p.name}: missing 'img' key (found: {sorted(zf.namelist())})")
            with zf.open("img.npy") as img_f:
                _require_within_budget(_npy_expanded_bytes(img_f), p.name, max_bytes)
        with np.load(p, allow_pickle=False) as z:
            arr = z["img"]
            arr = validate_cube_array(arr, p.name)
            energy_key = "energy_axis" if "energy_axis" in z else "energy"
            energy = _validate_energy(z[energy_key], arr.shape[-1], p) if energy_key in z else None
            channel = np.asarray(z["channel"]) if "channel" in z else None
            x_axis = np.asarray(z["x_axis"]) if "x_axis" in z else None
            y_axis = np.asarray(z["y_axis"]) if "y_axis" in z else None
            mask = np.asarray(z["mask"], dtype=bool) if "mask" in z else None
            attrs = {}
            if "attrs" in z:
                raw_attrs = z["attrs"].item()
                attrs = json.loads(raw_attrs) if isinstance(raw_attrs, str) else {}
                metadata = json.loads(attrs.get("metadata_json", "{}"))
            else:
                metadata = {}
        m, q = attrs.get("calibration_m"), attrs.get("calibration_q")
        return _adapt_legacy(p, arr, energy, channel, x_axis, y_axis, mask, metadata, m, q)

    if suffix == ".npy":
        with open(p, "rb") as f:
            _require_within_budget(_npy_expanded_bytes(f), p.name, max_bytes)
        arr = np.load(p, allow_pickle=False)
        arr = validate_cube_array(arr, p.name)
        return XrfCube(p, arr, None)

    if suffix in (".h5", ".hdf5"):
        with h5py.File(p, "r") as f:
            if "img" not in f:
                raise ValueError(f"{p.name}: missing 'img' dataset (found: {list(f.keys())})")
            ds = f["img"]
            if not isinstance(ds, h5py.Dataset):
                raise ValueError(f"{p.name}: 'img' must be a dataset, found {type(ds).__name__}")
            _require_within_budget(
                int(np.prod(ds.shape, dtype=np.int64)) * ds.dtype.itemsize, p.name, max_bytes)
            arr = np.asarray(ds[...])
            energy = _validate_energy(f["energy_axis"][...], ds.shape[-1], p) if "energy_axis" in f else None
            channel = np.asarray(f["channel"][...]) if "channel" in f else None
            x_axis = np.asarray(f["x_axis"][...]) if "x_axis" in f else None
            y_axis = np.asarray(f["y_axis"][...]) if "y_axis" in f else None
            mask = np.asarray(f["mask"][...], dtype=bool) if "mask" in f else None
            raw_meta = f.attrs.get("metadata_json", "{}")
            if isinstance(raw_meta, bytes):
                raw_meta = raw_meta.decode()
            metadata = json.loads(raw_meta)
            m, q = f.attrs.get("calibration_m"), f.attrs.get("calibration_q")
        arr = validate_cube_array(arr, p.name)
        return _adapt_legacy(p, arr, energy, channel, x_axis, y_axis, mask, metadata, m, q)

    raise ValueError(f"unsupported XRF file: {p.name} (expected .ome.tif[f], .fits, .h5, .npz or .npy)")


def _adapt_legacy(path, arr, energy=None, channel=None, x_axis=None, y_axis=None,
                  mask=None, metadata=None, m=None, q=None):
    h, w, c = arr.shape
    energy = _validate_energy(energy, c, path) if energy is not None else None
    if channel is not None and np.asarray(channel).shape != (c,):
        raise ValueError(f"{path.name}: channel axis must have {c} values")
    if x_axis is not None and np.asarray(x_axis).shape != (w,):
        raise ValueError(f"{path.name}: x_axis must have {w} values")
    if y_axis is not None and np.asarray(y_axis).shape != (h,):
        raise ValueError(f"{path.name}: y_axis must have {h} values")
    if mask is not None and np.asarray(mask).shape != (h, w):
        raise ValueError(f"{path.name}: mask must have shape {(h, w)}")
    return XrfCube(path, arr, energy,
                   np.asarray(mask, dtype=bool) if mask is not None else None,
                   np.asarray(channel) if channel is not None else None,
                   np.asarray(x_axis) if x_axis is not None else None,
                   np.asarray(y_axis) if y_axis is not None else None,
                   metadata or {}, float(m) if m is not None else None,
                   float(q) if q is not None else None)


def to_tile(cube: XrfCube, *, x: int = 0, y: int = 0, rot90: int = 0,
            flip_x: bool = False, flip_y: bool = False):
    """Convert a loaded cube to the processing :class:`Tile` reference type.

    Requires a valid calibration (m > 0, q finite): uncalibrated cubes must
    be calibrated first (metadata or reference points), never guessed.
    A file without an acquisition mask is treated as fully acquired
    (all-True mask); the UI surfaces that assumption (``cube.mask is None``).
    """
    if cube.calibration_m is None or cube.calibration_q is None:
        raise ValueError(f"{cube.path.name}: cube is not calibrated (m/q missing)")
    # A file without an acquisition mask is treated as fully acquired
    # (all-True mask); the UI surfaces this assumption from cube.mask is None.
    mask = cube.mask if cube.mask is not None else np.ones(cube.array.shape[:2], dtype=bool)
    from xrf_mosaic.processing import Tile
    return Tile(counts=cube.array, mask=mask, m=cube.calibration_m, q=cube.calibration_q,
                x=x, y=y, rot90=rot90, flip_x=flip_x, flip_y=flip_y)