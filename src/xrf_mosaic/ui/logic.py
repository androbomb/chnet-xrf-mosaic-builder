"""Pure callback logic for the four UI stages (M4/M5).

Each function takes the current :class:`~xrf_mosaic.ui.session.Session` plus
plain form values, mutates only that session, and returns a JSON-safe
``{"status": "ok"|"error", ...}`` payload. The Dash layer is a thin wrapper;
these functions are the unit-tested surface (T19/T20) — no browser needed.

Client-facing payloads never contain credentials (asserted by tests).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import __version__
from ..data import MAX_CUBE_BYTES, discover_local, load_cube, to_tile
from ..data.webdav import fetch_file, list_directory
from ..processing import (Constraint, Tile, choose_feature_windows, match_pair,
                          merge_tiles, mosaic_geometry, solve_positions,
                          tile_features)
from ..processing.calibration import (fit_calibration, fit_energy_grid,
                                      parse_decimal)
from .previews import window_weights

GRID_WARNING_KEV = 1e-3
CASCADE_STEP = 24          # initial visual cascade, NOT registration
HASH_CHUNK = 1 << 20


def _ok(**kw) -> dict:
    return {"status": "ok", **kw}


def _err(message: str) -> dict:
    return {"status": "error", "error": str(message)}


def _reset_after_fetch(sess) -> None:
    sess.cubes, sess.cube_names, sess.cube_errors = [], [], {}
    sess.cal, sess.transforms = {}, {}
    sess.tiles, sess.align_ready, sess.export_status, sess.window = None, False, None, None
    _reset_registration(sess)


# ---------------------------------------------------------------------------
# Stage 1: data access
# ---------------------------------------------------------------------------

def fetch_listing(sess, local_dir, webdav_url, webdav_user, webdav_pass,
                  allow_http: bool = False, session=None) -> dict:
    """List eligible files from exactly one source; store credentials only
    here (server-side session), never in the returned payload."""
    local = (local_dir or "").strip()
    dav = (webdav_url or "").strip()
    if bool(local) == bool(dav):
        return _err("Specify exactly one data source: a local directory or a WebDAV URL.")
    _reset_after_fetch(sess)
    sess.allow_http = bool(allow_http)
    try:
        if local:
            sess.local_directory = local
            sess.webdav_url = sess.webdav_username = sess.webdav_password = None
            paths = discover_local(local)
            entries = [{"name": p.name, "href": None, "size": p.stat().st_size} for p in paths]
        else:
            sess.webdav_url = dav
            sess.webdav_username = (webdav_user or "").strip() or None
            sess.webdav_password = (webdav_pass or "").strip() or None
            sess.local_directory = None
            raw = list_directory(dav, username=sess.webdav_username,
                                 password=sess.webdav_password, session=session,
                                 allow_http=sess.allow_http)
            entries = [{"name": e.name, "href": e.href, "size": e.size} for e in raw
                       if not e.is_directory]
    except Exception as exc:  # surfaced as an actionable alert
        sess.fetch_status, sess.fetch_error = "error", str(exc)
        return _err(f"{type(exc).__name__}: {exc}")
    if not entries:
        sess.fetch_status, sess.fetch_error = "error", "No supported files found"
        return _err("No supported files found in that location.")
    sess.entries, sess.fetch_status, sess.fetch_error = entries, "ok", None
    return _ok(entries=[{"name": e["name"], "size": e["size"]} for e in entries])


# ---------------------------------------------------------------------------
# Stage 2: open selected data
# ---------------------------------------------------------------------------

def open_selected(sess, selected: list[str], tmp_root: str | None = None,
                  session=None) -> dict:
    """Load the selected cubes. Per-file errors are reported, never dropped
    silently (ui_spec: file-specific alert)."""
    if not sess.entries:
        return _err("Fetch data first.")
    if not selected:
        return _err("Select at least one file.")
    by_name = {e["name"]: e for e in sess.entries}
    base = Path(tmp_root) if tmp_root else Path(tempfile.gettempdir()) / "xrf_mosaic" / sess.id
    cubes, names, errors = [], [], {}
    for name in selected:
        entry = by_name.get(name)
        if entry is None:
            errors[name] = "Not in the fetched listing (re-fetch data)."
            continue
        try:
            if entry["href"]:
                dest = base / name.replace("/", "_")
                if not dest.exists():
                    fetch_file(entry["href"], dest, username=sess.webdav_username,
                               password=sess.webdav_password, session=session,
                               allow_http=sess.allow_http)
                cube = load_cube(dest)
            else:
                cube = load_cube(Path(sess.local_directory) / name)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        cubes.append(cube)
        names.append(name)
    if not cubes:
        return _err("None of the selected files could be opened:\n" +
                    "\n".join(f"- {n}: {e}" for n, e in errors.items()))
    sess.cubes, sess.cube_names, sess.cube_errors = cubes, names, errors
    sess.cal = {i: {"m": c.calibration_m, "q": c.calibration_q,
                    "provenance": "metadata" if c.calibration_m is not None else "none",
                    "residual": None, "n_points": None}
                for i, c in enumerate(cubes)}
    sess.tiles, sess.align_ready, sess.export_status = None, False, None
    _reset_registration(sess)
    return _ok(loaded=[{"name": n, "shape": list(c.array.shape),
                        "calibrated": c.calibration_m is not None,
                        "has_mask": c.mask is not None}
                       for n, c in zip(names, cubes)],
               errors=errors)


# ---------------------------------------------------------------------------
# Stage 3: calibration
# ---------------------------------------------------------------------------

def _grid_warning(cube) -> str | None:
    """Non-uniform energy grid => a linear m/q is an approximation: warn with
    the max deviation from the fitted line (ui_spec: non-linear grid warning)."""
    if cube.energy is None:
        return None
    _, _, residual = fit_energy_grid(cube.energy)
    if residual > GRID_WARNING_KEV:
        return (f"Stored energy grid is not uniform (max deviation "
                f"{residual:.3g} keV from a linear fit).")
    return None


def tile_state(sess, i: int) -> dict:
    """Full calibration state of one tile for the stage-3 row."""
    if i < 0 or i >= len(sess.cubes):
        return _err(f"Tile index {i} out of range")
    cube = sess.cubes[i]
    cal = sess.cal[i]
    return _ok(name=sess.cube_names[i], shape=list(cube.array.shape),
               depth=cube.array.shape[-1],
               m=cal["m"], q=cal["q"], provenance=cal["provenance"],
               residual=cal["residual"], n_points=cal["n_points"],
               calibrated=cal["m"] is not None and cal["q"] is not None,
               has_mask=cube.mask is not None,
               grid_warning=_grid_warning(cube),
               metadata_m=cube.calibration_m, metadata_q=cube.calibration_q)


def _txt(v) -> str:
    return "" if v is None else str(v).strip()


def apply_calibration(sess, i: int, m_text, q_text, ref_pairs: list[tuple]) -> dict:
    """Apply a manual m/q or a fit from (channel, energy) reference points.

    ref_pairs: list of (channel, energy) values (str or number from the
    inputs); >=2 valid pairs -> fit (2-point exact, >=3 OLS with residuals).
    Manual values win only when no valid reference pairs are given. The
    result is stored in the session.
    """
    if i < 0 or i >= len(sess.cubes):
        return _err(f"Tile index {i} out of range")
    cube = sess.cubes[i]
    valid = [(c, e) for c, e in ref_pairs if _txt(c) != "" and _txt(e) != ""]
    if len(valid) >= 2:
        try:
            fit = fit_calibration(valid, n_channels=cube.array.shape[-1])
        except ValueError as exc:
            return _err(f"Reference fit: {exc}")
        m, q, prov, resid, n = fit.m, fit.q, "fit", fit.max_abs_residual, fit.n_points
    elif valid:
        return _err("Add at least two reference points (or fill m and q directly).")
    else:
        try:
            m, q = parse_decimal(m_text), parse_decimal(q_text)
        except ValueError as exc:
            return _err(f"m/q: {exc}")
        if m <= 0:
            return _err("Calibration requires m > 0.")
        prov, resid, n = "manual", None, None
    sess.cal[i] = {"m": m, "q": q, "provenance": prov, "residual": resid, "n_points": n}
    return _ok(m=m, q=q, provenance=prov, residual=resid, n_points=n,
               calibrated=True, **({"max_abs_residual_keV": resid} if resid is not None else {}))


def all_calibrated(sess) -> bool:
    return bool(sess.cubes) and all(
        c["m"] is not None and c["q"] is not None for c in sess.cal.values())


def clear_session(sess) -> None:
    """Free everything a session holds in RAM (request 2026-12-01d):
    opened cubes (numpy arrays), calibration, transforms, window,
    fetched listing, credentials and last export targets. The session id
    (i.e. the browser tab) is kept so the UI keeps working."""
    sess.webdav_url = None
    sess.webdav_username = None
    sess.webdav_password = None
    sess.local_directory = None
    sess.allow_http = False
    sess.entries = []
    sess.fetch_status = None
    sess.fetch_error = None
    sess.cubes = []
    sess.cube_names = []
    sess.cube_errors = {}
    sess.cal = {}
    sess.transforms = {}
    sess.align_ready = False
    sess.window = None
    sess.window_ver = 0
    sess.export_status = None
    sess.last_output = None
    sess.last_meta = None
    _reset_registration(sess)


def _pitch(axis: np.ndarray | None) -> float | None:
    a = np.asarray(axis, dtype=np.float64) if axis is not None else None
    if a is None or a.size < 2 or not np.all(np.diff(a) > 0):
        return None
    return float(np.median(np.diff(a)))


def begin_alignment(sess) -> dict:
    """Gate to stage 4: all calibrated + consistent pixel pitch (MVP).

    No auto-registration (DEFER decision): tiles start in a visual cascade;
    the user drags them to the final geometry.
    """
    if sess.align_ready:
        # idempotent: re-clicking "Align maps" (e.g. after a page refresh
        # restore) must NOT reset the user's alignment to the cascade.
        return _ok(pitch_note="Alignment already active — existing tile positions kept.",
                   tiles=[{"i": i, "name": sess.cube_names[i],
                           "w": sess.cubes[i].array.shape[1],
                           "h": sess.cubes[i].array.shape[0]}
                          for i in range(len(sess.cubes))])
    if not all_calibrated(sess):
        return _err("All tiles need a valid m/q calibration before aligning.")
    depths = {c.array.shape[-1] for c in sess.cubes}
    if len(depths) != 1:
        return _err(f"All cubes must have the same channel depth D, got {sorted(depths)}.")
    known = []
    for i, c in enumerate(sess.cubes):
        px, py = _pitch(c.x_axis), _pitch(c.y_axis)
        if px is None and py is None:
            continue
        if px is not None and py is not None and not np.isclose(px, py, rtol=1e-3, atol=1e-9):
            return _err(f"{sess.cube_names[i]}: x and y pixel pitches differ "
                        f"({px:.6g} vs {py:.6g}); square pixels are required (MVP).")
        known.append((i, px if px is not None else py))
    note = ("No spatial axes in the files: assuming identical pixel pitch "
            "(documented assumption).")
    if len(known) >= 2:
        pitches = [p for _, p in known]
        ref = pitches[0]
        if not all(np.isclose(p, ref, rtol=1e-3, atol=1e-9) for p in pitches[1:]):
            return _err("Tiles have inconsistent pixel pitches "
                        f"({[f'{p:.6g}' for p in pitches]}); equal pitch is required (MVP).")
        note = f"Equal pixel pitch verified from spatial axes: {ref:.6g}."
    tiles = []
    for i, c in enumerate(sess.cubes):
        eff = dataclasses.replace(c, calibration_m=sess.cal[i]["m"],
                                  calibration_q=sess.cal[i]["q"])
        tile = to_tile(eff, x=i * CASCADE_STEP, y=i * CASCADE_STEP)
        tiles.append(tile)
        sess.transforms[i] = {"x": i * CASCADE_STEP, "y": i * CASCADE_STEP, "rot90": 0,
                              "z": 0, "flip_x": False, "flip_y": False,
                              "visible": True, "opacity": 1.0}
    sess.tiles = tiles
    sess.align_ready = True
    _reset_registration(sess)
    return _ok(pitch_note=note,
               tiles=[{"i": i, "name": sess.cube_names[i],
                       "w": t.counts.shape[1], "h": t.counts.shape[0]}
                      for i, t in enumerate(tiles)])


# ---------------------------------------------------------------------------
# Stage 4: alignment state + export
# ---------------------------------------------------------------------------

_TRANSFORM_KEYS = {"x": int, "y": int, "rot90": int, "z": int,
                   "flip_x": bool, "flip_y": bool,
                   "visible": bool, "opacity": float}


def set_transform(sess, i: int, patch: dict) -> dict:
    """Apply a partial transform (drag release, nudge, rotate, flip, ...).

    Phase-I MEDIUM-03: all fields are validated into a candidate dict
    BEFORE commit, so an invalid field can never leave the state partially
    mutated. Integers must arrive integral (no int(2.7) truncation), flags
    must be true booleans (bool('false') is True), values must be finite.
    """
    if not sess.align_ready or i not in sess.transforms:
        return _err("Alignment is not active (stage 3 -> Align maps first).")
    cur = sess.transforms[i]
    candidate = dict(cur)
    for key, cast in _TRANSFORM_KEYS.items():
        if key not in patch or patch[key] is None:
            continue
        raw = patch[key]
        if cast is bool:
            # true booleans only: bool('false') is True, bool(0) is False
            if not isinstance(raw, bool):
                return _err(f"Transform field {key!r} must be a boolean, got {raw!r}")
            candidate[key] = raw
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
                or not np.isfinite(raw):
            return _err(f"Transform field {key!r} has a bad value: {raw!r}")
        if cast is int and not float(raw).is_integer():
            return _err(f"Transform field {key!r} must be an integer pixel, "
                        f"got {raw!r}" if key in ("x", "y")
                        else f"Transform field {key!r} must be an integer, "
                             f"got {raw!r}")
        value = cast(raw)
        if key == "rot90":
            value %= 4
        if key == "opacity" and not (0.0 <= value <= 1.0):
            return _err("Opacity must be in [0, 1].")
        candidate[key] = value
    sess.transforms[i] = candidate  # single atomic commit
    # M3 bookkeeping: every accepted transform is a (possibly manual) edit,
    # so it must invalidate any pending proposal (race guard) and, once the
    # user has placed a tile by hand, the last Undo snapshot.
    sess.transforms_ver += 1
    if set(patch) & _PLACEMENT_FIELDS:
        sess.undo_snapshot = None
    return _ok(transform=dict(candidate))


def set_window(sess, line_name: str | None, e_kev: float | None, width_kev: float | None) -> dict:
    if line_name:
        sess.window = (line_name, float(e_kev), float(width_kev))
        sess.window_ver += 1
    else:
        sess.window = None
        sess.window_ver += 1
    return _ok(window=[line_name, e_kev, width_kev] if line_name else None,
               window_ver=sess.window_ver)


def _sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(HASH_CHUNK), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _build_metadata(sess, tiles, geom, energy, m_f, q_f,
                    n_events: int | None = None) -> dict:
    """Mosaic provenance metadata (data_contract "Mosaic output").

    Per-input file, hash and applied transform (incl. display-only
    z/opacity/visible) — enough to recreate the mosaic from the metadata
    alone (request 2026-12-01). ``n_events`` is None for metadata-only
    exports: the mosaic was never computed, so we do not claim a total
    (Phase-I HIGH-02).
    """
    provenance = {
        "tool": f"chnet-xrf-mosaic-builder {__version__}",
        "algorithm": {"grid_harmonization": "conservative_rebin (fractional bin overlap)",
                      "overlap_policy": "unweighted_mean",
                      "rounding": "half_up",
                      "equal_pixel_assumption": True,
                      "mask_assumption": {sess.cube_names[i]: "fully acquired (no mask in file)"
                                          for i, c in enumerate(sess.cubes) if c.mask is None},
                      "recreate": ("open each input file, apply its transform "
                                   "(x, y in target pixels, rot90 = counter-clockwise "
                                   "90deg steps via np.rot90, flip_x/flip_y = "
                                   "post-rotate flips), then merge with "
                                   "grid_harmonization + overlap_policy")},
        "origin_xy": list(geom.origin_xy),
        "coordinate_system": "transformed aligned tile pixels",
        "inputs": [],
    }
    for i, t in enumerate(tiles):
        c = sess.cubes[i]
        cal = sess.cal[i]
        provenance["inputs"].append({
            "name": sess.cube_names[i], "file": str(c.path),
            "format": (c.metadata or {}).get("source_format"),
            "sha256": _sha256(c.path),
            "original_m": c.calibration_m, "original_q": c.calibration_q,
            "applied_m": cal["m"], "applied_q": cal["q"],
            "provenance": cal["provenance"],
            "reference_residual_keV": cal["residual"],
            "transform": {"x": t.x, "y": t.y, "rot90": t.rot90,
                          "flip_x": t.flip_x, "flip_y": t.flip_y,
                          "z": sess.transforms[i].get("z", 0),
                          "opacity": sess.transforms[i].get("opacity", 1.0),
                          "visible": sess.transforms[i].get("visible", True)},
            "source_energy_edges": [float(geom.source_edges[i][0]),
                          float(geom.source_edges[i][-1])],
        })
    H, W, D = geom.height, geom.width, geom.depth
    metadata = {
        # xrfraw.io._attrs requires these top-level keys on every written file
        "format": "data-only",
        "source_file": "chnet-xrf-mosaic-builder",
        "n_channels": int(D),
        "dtype": "uint32",  # mosaic output is always uint32 counts
        "n_events": n_events,
        "software": f"chnet-xrf-mosaic-builder {__version__}",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration": {"m": m_f, "q": q_f, "convention": "bin-mean",
                        "energy_unit": "keV",
                        "provenance": "mosaic target-bin centres (post-rebin)"},
        # mosaic-specific provenance (data_contract "Mosaic output")
        "provenance": provenance,
        "mosaic": {"m_target": m_f, "q_target": q_f,
                   "overlap_policy": "unweighted_mean", "rounding": "half_up"},
    }
    x_axis = np.arange(W, dtype=np.float64)
    y_axis = np.arange(H, dtype=np.float64)
    metadata["grid"] = {"x_min": float(x_axis[0]), "x_step": 1.0,
                        "y_min": float(y_axis[0]), "y_step": 1.0}
    metadata["units"] = {"x": "pixel", "y": "pixel"}
    return metadata


def generate_mosaic(sess, fmt: str, out_path: str) -> dict:
    """Preflight -> merge -> atomic write -> read-back verification (T22 core)."""
    if not sess.align_ready or not sess.tiles:
        return _err("Align the tiles first (stage 3 -> Align maps).")
    if fmt not in ("ome", "npz", "h5", "fits"):
        return _err(f"Unknown output format {fmt!r} (ome/npz/h5/fits).")
    tiles = [dataclasses.replace(t, x=sess.transforms[i]["x"], y=sess.transforms[i]["y"],
                                 rot90=sess.transforms[i]["rot90"],
                                 flip_x=sess.transforms[i]["flip_x"],
                                 flip_y=sess.transforms[i]["flip_y"])
             for i, t in enumerate(sess.tiles)]
    try:
        result = merge_tiles(tiles)
    except Exception as exc:
        return _err(f"Merge: {type(exc).__name__}: {exc}")
    H, W, D = result.counts.shape
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return _err(f"Destination already exists: {out} (no implicit overwrite).")
    if result.counts.nbytes > MAX_CUBE_BYTES:
        return _err(f"Mosaic is ~{result.counts.nbytes // (1024 * 1024)} MB; "
                    f"exceeds the {MAX_CUBE_BYTES // (1024 * 1024)} MB output cap.")
    energy = result.energy
    m_f = float(energy[1] - energy[0]) if D > 1 else \
        float(result.energy_edges[1] - result.energy_edges[0])
    q_f = float(energy[0])
    x_axis = np.arange(W, dtype=np.float64)
    y_axis = np.arange(H, dtype=np.float64)
    mask = result.mask
    metadata = _build_metadata(sess, tiles, result.geometry, energy, m_f, q_f,
                               n_events=int(result.counts.sum()))
    try:
        from xrfraw import Dataset, write_dataset
        ds = Dataset(img=result.counts, channel=np.arange(D, dtype=np.int64),
                     x_axis=x_axis, y_axis=y_axis, mask=mask,
                     metadata=metadata, source_file="chnet-xrf-mosaic-builder",
                     n_events=int(result.counts.sum()), energy=energy,
                     calibration_m=m_f, calibration_q=q_f, calibrated=True)
        written = write_dataset(ds, out, fmt=fmt, overwrite=False)
    except Exception as exc:
        return _err(f"Write: {type(exc).__name__}: {exc}")
    # Sidecar metadata next to the file, from the SAME dict embedded in the
    # OME: it can never describe a different session state than the file
    # (2026-12-01g: a stale 'Metadati only' sidecar did not match the file).
    # Overwrites an older sidecar on purpose — the file is the anchor.
    base = str(out)[:-len(_FMT_EXT[fmt])]
    try:
        Path(base + ".metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8")
        Path(base + ".metadata.xml").write_text(_to_xml(metadata), encoding="utf-8")
    except Exception as exc:
        return _err(f"Write sidecar: {type(exc).__name__}: {exc} "
                    f"(mosaic file already written: {out})")
    # read-back verification (T22 core): reload and compare
    try:
        back = load_cube(written)
        counts_ok = bool(np.array_equal(np.asarray(back.array), result.counts))
        energy_ok = bool(np.allclose(np.asarray(back.energy, dtype=np.float64), energy,
                                     rtol=1e-5, atol=1e-9))
        mask_ok = bool(np.array_equal(np.asarray(back.mask, dtype=bool), mask))
        total_ok = int(np.asarray(back.array).sum()) == int(result.counts.sum())
    except Exception as exc:
        counts_ok = energy_ok = mask_ok = total_ok = False
        verify_err = f"{type(exc).__name__}: {exc}"
    else:
        verify_err = None
    verification = {"counts_exact": counts_ok, "energy_ok": energy_ok,
                    "mask_ok": mask_ok, "total_counts_ok": total_ok,
                    "error": verify_err}
    sess.export_status = {"path": str(written), "shape": [H, W, D],
                          "coverage_max": int(result.coverage.max()),
                          "coverage_min_acquired": int(result.coverage[result.mask].min())
                          if result.mask.any() else 0,
                          "file_bytes": written.stat().st_size,
                          "verification": verification}
    status = "ok" if all([counts_ok, energy_ok, mask_ok, total_ok]) else "warning"
    payload = _ok(path=str(written), shape=[H, W, D],
                  coverage_max=int(result.coverage.max()),
                  origin_xy=list(result.origin_xy),
                  file_bytes=written.stat().st_size,
                  verification=verification,
                  # FITS stores the uint32 mosaic natively (BZERO offset);
                  # read-back verification below is the authority (2026-12-02).
                  note=None)
    if status == "warning":
        failed = [k for k in ("counts_exact", "energy_ok", "mask_ok",
                              "total_counts_ok") if not verification[k]]
        payload["status"] = "warning"
        payload["error"] = ("Mosaic written, but read-back verification "
                            f"FAILED: {verify_err or ', '.join(failed)}")
    return payload


# ---------------------------------------------------------------------------
# Stage 5: output naming (2026-12-01: the CODE owns the extension — the
# user typed "mosaic.tif" and the app answered "Unsupported output
# extension"; the format radio is the single source of truth now)
# ---------------------------------------------------------------------------

_FMT_EXT = {"ome": ".ome.tif", "npz": ".npz", "h5": ".h5", "fits": ".fits"}
_STRIP_EXTS = (".ome.tif", ".ome.tiff", ".tif", ".tiff", ".npz",
               ".h5", ".hdf5", ".fits", ".fit")



def _xml_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _to_xml(metadata: dict) -> str:
    """JSON-safe metadata dict -> XML document (stdlib only, no deps)."""
    import xml.etree.ElementTree as ET

    def build(parent, value):
        if isinstance(value, dict):
            for k, v in value.items():
                build(ET.SubElement(parent, str(k)), v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                build(ET.SubElement(parent, "item"), v)
        else:
            parent.text = _xml_text(value)

    root = ET.Element("xrf_mosaic_metadata")
    build(root, metadata)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(root, encoding="unicode") + "\n")


def export_metadata(sess, stem: str) -> dict:
    """Metadata-only export: ``<stem>.metadata.json`` + ``<stem>.metadata.xml``
    carrying everything needed to recreate the mosaic (input files + hashes,
    per-tile transforms, calibration, grid) (request 2026-12-01)."""
    if not sess.align_ready or not sess.tiles:
        return _err("Align the tiles first (stage 3 -> Align maps).")
    tiles = [dataclasses.replace(t, x=sess.transforms[i]["x"],
                                 y=sess.transforms[i]["y"],
                                 rot90=sess.transforms[i]["rot90"],
                                 flip_x=sess.transforms[i]["flip_x"],
                                 flip_y=sess.transforms[i]["flip_y"])
             for i, t in enumerate(sess.tiles)]
    # Geometry only (Phase-I HIGH-02): a metadata-only export must not run
    # the full merge; n_events stays null — the mosaic is not computed.
    try:
        geom = mosaic_geometry(tiles)
    except Exception as exc:
        return _err(f"Geometry: {type(exc).__name__}: {exc}")
    D = geom.depth
    energy = (geom.energy_edges[:-1] + geom.energy_edges[1:]) / 2
    m_f = float(energy[1] - energy[0]) if D > 1 else \
        float(geom.energy_edges[1] - geom.energy_edges[0])
    q_f = float(energy[0])
    metadata = _build_metadata(sess, tiles, geom, energy, m_f, q_f)
    stem = (stem or "").strip() or "mosaic"
    base = Path(stem).expanduser()
    base.parent.mkdir(parents=True, exist_ok=True)
    jp, xp = Path(stem + ".metadata.json"), Path(stem + ".metadata.xml")
    if jp.exists() or xp.exists():
        return _err(f"Destination already exists: {jp} or {xp} (no implicit overwrite).")
    try:
        jp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        xp.write_text(_to_xml(metadata), encoding="utf-8")
    except Exception as exc:
        return _err(f"Write: {type(exc).__name__}: {exc}")
    return _ok(paths=[str(jp), str(xp)],
               bytes=[jp.stat().st_size, xp.stat().st_size])


def final_output_path(name, fmt, out_dir=None):
    """Resolve the export path: the user provides the base name only.

    A trailing known output extension is stripped first, so
    'mosaic.ome.tif' + ome -> 'mosaic.ome.tif' and 'mosaic' + npz ->
    'mosaic.npz'. The extension always comes from the chosen format.
    out_dir (server-side directory, 2026-12-01c) is prepended when given;
    an absolute base name wins over out_dir.
    """
    if fmt not in _FMT_EXT:
        raise ValueError(f"Unknown output format {fmt!r} (ome/npz/h5/fits).")
    stem = (name or "").strip()
    if not stem:
        raise ValueError("Type a file name — the extension is added by the app.")
    low = stem.lower()
    for ext in _STRIP_EXTS:
        if low.endswith(ext):
            stem = stem[:len(stem) - len(ext)]
            break
    if not stem:
        raise ValueError("Type a file name without extension (e.g. 'mosaic'); "
                         "the extension is added by the app.")
    fname = stem + _FMT_EXT[fmt]
    d = (out_dir or "").strip()
    if d:
        return str(Path(d) / fname)  # absolute stem wins over out_dir
    return fname


# ---------------------------------------------------------------------------
# Stage 4: multi-selection (2026-12-01)
# ---------------------------------------------------------------------------

def select_action(current, action, n_tiles):
    """Canvas click -> multi-selection list.

    action: 'sel:i' (plain click -> single selection), 'tgl:i'
    (ctrl/meta+click -> toggle i in/out), 'rng:i' (shift+click ->
    contiguous range from the last selected tile). Returns a new
    selection list, or None when nothing should change.
    """
    sel = []
    for i in (current or []):
        try:
            ii = int(i)
        except (TypeError, ValueError):
            continue
        if 0 <= ii < n_tiles and ii not in sel:
            sel.append(ii)
    if not action:
        return None
    parts = str(action).split(":", 1)
    if len(parts) != 2 or not parts[1].lstrip("+-").isdigit():
        return None
    kind = parts[0]
    try:
        i = int(parts[1])
    except ValueError:
        return None
    if kind not in ("sel", "tgl", "rng") or not 0 <= i < n_tiles:
        return None
    if kind == "sel":
        return [i]
    if kind == "tgl":
        return [j for j in sel if j != i] if i in sel else sel + [i]
    anchor = sel[-1] if sel else i
    lo, hi = sorted((anchor, i))
    return list(range(lo, hi + 1))


# ---------------------------------------------------------------------------
# Stage 4: registration (phase2 M3) — Optimise placing, Undo, Inspect overlap
# ---------------------------------------------------------------------------
# "Optimise placing" = M1 pair matching + M2 robust graph solve, exposed as
# a PURE proposal: none of the functions below moves a tile on its own.
# Applying the proposal and Undo are separate, user-confirmed session
# actions. The sess.transforms_ver counter guards the proposal against
# concurrent edits (race guard): if any transform changes between computing
# and applying it, the apply is refused.

_PLACEMENT_FIELDS = {"x", "y", "rot90", "flip_x", "flip_y"}


def _reset_registration(sess) -> None:
    """Drop all M3 bookkeeping (fetch / clear / (re)align)."""
    sess.transforms_ver = 0
    sess.undo_snapshot = None
    sess.pending_proposal = None


def _orient_pair(counts, mask, transform):
    """Apply the tile's rot90 (counter-clockwise steps) then its flips to a
    cube or to its 2-D mask — the same orientation mosaic._oriented and the
    canvas /tiles route use, so registration sees exactly what the user
    sees on the canvas."""
    counts = None if counts is None else np.asarray(counts)
    mask = None if mask is None else np.asarray(mask)
    if transform.get("rot90"):
        if counts is not None:
            counts = np.rot90(counts, transform["rot90"], axes=(0, 1))
        if mask is not None:
            mask = np.rot90(mask, transform["rot90"], axes=(0, 1))
    if transform.get("flip_x"):
        if counts is not None:
            counts = counts[:, ::-1]
        if mask is not None:
            mask = mask[:, ::-1]
    if transform.get("flip_y"):
        if counts is not None:
            counts = counts[::-1]
        if mask is not None:
            mask = mask[::-1]
    return counts, mask


def tile_map_for_display(cube, cal: dict, transform: dict, window) -> np.ndarray:
    """Native-resolution oriented 2-D counts map (Y, X) of one tile.

    Same window integration as the canvas preview (fractional boundary
    bins, previews.window_weights) but without the preview downscale:
    inspect_overlap crops it at native pixel resolution.
    """
    counts, _ = _orient_pair(cube.array, None, transform)
    if window is not None and window[1] is not None:
        _, e, w = window
        try:
            if cube.energy is not None:
                wts = window_weights(counts.shape[-1], e - w / 2, e + w / 2,
                                     energy=cube.energy)
            else:
                wts = window_weights(counts.shape[-1], e - w / 2, e + w / 2,
                                     m=cal["m"], q=cal["q"])
            return counts @ wts
        except ValueError:
            pass  # window outside the energy range -> total, like the canvas
    return counts.sum(axis=2)


def optimise_placing(sess, *, scope: str, selected: list[int] | None = None,
                     anchor: int, radius: int) -> dict:
    """Match the tile pairs (M1) and solve the position graph (M2).

    The result is a PURE proposal stored as sess.pending_proposal: no tile
    moves. It only becomes real when the user confirms it through
    apply_proposal (a separate, explicit action), which re-checks the
    transforms_ver race guard before committing.

    scope 'all': every tile may move (anchor fixed).
    scope 'selected': exactly one selected tile may move; the anchor is the
    fixed reference and must be a different tile.
    """
    if not sess.align_ready:
        return _err("Alignment is not active (stage 3 -> Align maps first).")
    n_tiles = len(sess.cubes)
    if n_tiles < 2:
        return _err("Optimise placing needs at least two tiles.")
    if scope not in ("all", "selected"):
        return _err("scope must be 'all' or 'selected'.")
    selected = [i for i in (selected or [])
                if isinstance(i, int) and 0 <= i < n_tiles]
    if scope == "selected":
        if len(selected) != 1:
            return _err("Select exactly one tile for the 'selected' scope: "
                        "it is the tile that may move.")
        if anchor == selected[0]:
            return _err("The anchor must be a different tile than the "
                        "selected one (the anchor is the fixed reference).")
    if anchor not in sess.transforms:
        return _err(f"Anchor tile {anchor} is not in the alignment.")
    radius = int(radius)
    if radius < 0:
        return _err("Search radius must be >= 0 px.")

    positions = {i: (t["x"], t["y"]) for i, t in sess.transforms.items()}
    oriented, masks = {}, {}
    for i, c in enumerate(sess.cubes):
        counts, mask = _orient_pair(c.array, c.mask, sess.transforms[i])
        oriented[i], masks[i] = counts, mask
    tiles = [Tile(counts=c.array,
                  mask=(c.mask if c.mask is not None
                        else np.ones(c.array.shape[:2], dtype=bool)),
                  m=sess.cal[i]["m"], q=sess.cal[i]["q"],
                  x=positions[i][0], y=positions[i][1],
                  rot90=sess.transforms[i]["rot90"],
                  flip_x=sess.transforms[i]["flip_x"],
                  flip_y=sess.transforms[i]["flip_y"])
             for i, c in enumerate(sess.cubes)]
    try:
        chosen = choose_feature_windows(tiles)
    except ValueError as exc:
        return _err(f"Feature windows: {exc}")
    feats = {i: tile_features(oriented[i], sess.cal[i]["m"], sess.cal[i]["q"],
                              windows=chosen)
             for i in range(n_tiles)}
    common = set.intersection(*[set(f.maps) for f in feats.values()])
    win_keys = [f"{c:.2f}keV" for c in chosen if f"{c:.2f}keV" in common]
    if len(win_keys) >= 2:
        keys, heldout = tuple(win_keys[:-1]), (win_keys[-1],)
    else:
        keys, heldout = tuple(["total"] + win_keys), ()

    if scope == "selected":
        pairs = [(selected[0], j) for j in range(n_tiles) if j != selected[0]]
    else:
        pairs = [(i, j) for i in range(n_tiles) for j in range(i + 1, n_tiles)]
    constraints, pair_info = [], []
    for i, j in pairs:
        base = (positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1])
        wa, ha = oriented[i].shape[1], oriented[i].shape[0]
        wb, hb = oriented[j].shape[1], oriented[j].shape[0]
        # cheap pre-gate: no shift within radius can make B overlap A
        if (base[0] >= wa + radius or base[0] <= -(wb + radius)
                or base[1] >= ha + radius or base[1] <= -(hb + radius)):
            continue
        m = match_pair(feats[i], feats[j], base, radius=radius, keys=keys,
                       heldout_keys=heldout, mask_a=masks[i], mask_b=masks[j],
                       cube_a=oriented[i], cube_b=oriented[j])
        if m.best is None:
            pair_info.append({"i": i, "j": j, "score": None, "id_x": False,
                              "id_y": False,
                              "reason": "no overlap in the search radius"})
            continue
        id_x = bool(m.axes["x"]["identifiable"])
        id_y = bool(m.axes["y"]["identifiable"])
        if not id_x and not id_y:
            pair_info.append({"i": i, "j": j, "score": float(m.best["score"]),
                              "id_x": False, "id_y": False,
                              "reason": "no identifiable axis (wide ridge)"})
            continue
        constraints.append(
            Constraint(i, j, m.best["relative_xy"][0], m.best["relative_xy"][1],
                       weight=min(1.0, max(0.05, float(m.best["score"]))),
                       identifiable_x=id_x, identifiable_y=id_y))
        pair_info.append({"i": i, "j": j, "score": float(m.best["score"]),
                          "id_x": id_x, "id_y": id_y, "reason": None})
    try:
        proposal = solve_positions(positions, constraints, anchor=anchor,
                                   radius=radius, scope=scope,
                                   selected=selected[0]
                                   if scope == "selected" else None)
    except ValueError as exc:
        return _err(f"Graph solve: {exc}")
    per_tile = []
    for i in sorted(positions):
        q = proposal.per_tile_quality[i]
        mine = [p for p in pair_info if p["i"] == i or p["j"] == i]
        scores = [p["score"] for p in mine if p["score"] is not None]
        per_tile.append({
            "i": i, "name": sess.cube_names[i],
            "dx": q["dx"], "dy": q["dy"], "moved": q["moved"],
            "in_range": q["in_range"], "reason": q["reason"],
            "n_pairs": len(mine),
            "best_score": max(scores) if scores else None,
            "identifiable_x": bool(mine) and all(p["id_x"] for p in mine),
            "identifiable_y": bool(mine) and all(p["id_y"] for p in mine),
        })
    sess.pending_proposal = {
        "ver": sess.transforms_ver,
        "positions": {str(i): list(p) for i, p in
                      proposal.proposed_positions.items()},
        "scope": scope, "anchor": anchor, "radius": radius,
    }
    return _ok(scope=scope, anchor=anchor, radius=radius,
               windows=[f"{c:.2f}keV" for c in chosen],
               heldout=list(heldout),
               n_pairs=len(constraints),
               pair_info=pair_info,
               per_tile=per_tile,
               n_moved=sum(1 for t in per_tile if t["moved"]),
               positions={str(i): list(p) for i, p in
                          proposal.proposed_positions.items()},
               disconnected=list(proposal.diagnostics.get("disconnected_nodes", [])),
               rejected_edges=[e["reason"] for e in proposal.rejected_edges])


def apply_proposal(sess) -> dict:
    """Apply the pending Optimise-placing proposal (user-confirmed step).

    The Undo snapshot is captured atomically BEFORE any transform changes;
    transforms_ver is bumped exactly once for the whole batch. Refused when
    no proposal is pending or when the proposal is stale (transforms
    changed after it was computed — the race guard).
    """
    p = sess.pending_proposal
    if p is None:
        return _err("No proposal to apply — run Optimise placing first.")
    if p["ver"] != sess.transforms_ver:
        sess.pending_proposal = None
        return _err("Tiles were moved after the proposal was computed — "
                    "re-run Optimise placing.")
    moved = []
    for i in sorted(int(k) for k in p["positions"]):
        x, y = (int(v) for v in p["positions"][str(i)])
        cur = sess.transforms.get(i)
        if cur is None:
            continue
        if (cur["x"], cur["y"]) != (x, y):
            moved.append((i, x - cur["x"], y - cur["y"]))
    if not moved:
        sess.pending_proposal = None
        return _ok(moved=[], note="Nothing to move — the tiles are already "
                                  "at the proposed positions.")
    sess.undo_snapshot = {i: dict(t) for i, t in sess.transforms.items()}
    for i, dx, dy in moved:
        t = sess.transforms[i]
        t["x"] += dx
        t["y"] += dy
    sess.transforms_ver += 1  # one bump for the whole batch
    sess.pending_proposal = None
    return _ok(moved=[[i, dx, dy] for i, dx, dy in moved])


def undo_placing(sess) -> dict:
    """Restore the transforms captured before the last applied Optimise
    placing. Single Undo target: a manual placement edit already cleared
    the snapshot (see set_transform), so Undo reports it instead of
    guessing what to revert."""
    if sess.undo_snapshot is None:
        return _err("Nothing to undo: no applied Optimise placing yet, or a "
                    "manual placement edit already invalidated the snapshot.")
    sess.transforms = {i: dict(t) for i, t in sess.undo_snapshot.items()}
    sess.undo_snapshot = None
    sess.transforms_ver += 1
    sess.pending_proposal = None
    return _ok(transforms={str(i): dict(t) for i, t in sess.transforms.items()})


def inspect_overlap(sess, a: int, b: int, *, zoom: int = 1, roi=None,
                    window=None) -> dict:
    """Native-resolution view of two tiles' overlap (pure — no mutation).

    Both tiles are rendered with the CURRENT display map at native
    resolution (window or total). ``window=None`` follows the canvas
    window (sess.window); an explicit (name, e_kev, w_kev) tuple renders
    a different element than the canvas (M3 ovl-line picker, 2026-12-03).
    The crops are the intersection of the two bounding boxes, optionally
    intersected with a user ROI (canvas coordinates) and shrunk about its
    centre by ``zoom`` (1/2/4/8). Unacquired pixels are NaN so plotly
    renders them transparently.
    """
    if not sess.align_ready:
        return _err("Alignment is not active (stage 3 -> Align maps first).")
    if a is None or b is None or a == b:
        return _err("Pick two different aligned tiles.")
    if a not in sess.transforms or b not in sess.transforms:
        return _err("Both tiles must be in the alignment.")
    if int(zoom) not in (1, 2, 4, 8):
        return _err("Zoom must be 1x, 2x, 4x or 8x.")
    ta, tb = sess.transforms[a], sess.transforms[b]
    win = window if window is not None else sess.window
    ma = tile_map_for_display(sess.cubes[a], sess.cal[a], ta, win)
    mb = tile_map_for_display(sess.cubes[b], sess.cal[b], tb, win)
    wa, ha = ma.shape[1], ma.shape[0]
    wb, hb = mb.shape[1], mb.shape[0]
    ax, ay, bx, by = ta["x"], ta["y"], tb["x"], tb["y"]
    ox0, oy0 = max(ax, bx), max(ay, by)
    ox1, oy1 = min(ax + wa, bx + wb), min(ay + ha, by + hb)
    if ox1 <= ox0 or oy1 <= oy0:
        return _err("The two tiles do not overlap at their current positions.")
    full = [ox0, oy0, ox1 - ox0, oy1 - oy0]
    x, y, w, h = full
    if roi is not None:
        try:
            rx, ry, rw, rh = (int(v) for v in roi)
        except (TypeError, ValueError):
            return _err("ROI values must be integers (canvas pixels).")
        if rw <= 0 or rh <= 0:
            return _err("ROI width and height must be positive.")
        ix0, iy0 = max(ox0, rx), max(oy0, ry)
        ix1, iy1 = min(ox1, rx + rw), min(oy1, ry + rh)
        if ix1 <= ix0 or iy1 <= iy0:
            return _err("The ROI does not intersect the tiles' overlap.")
        x, y, w, h = ix0, iy0, ix1 - ix0, iy1 - iy0
    w2 = max(1, int(round(w / zoom)))
    h2 = max(1, int(round(h / zoom)))
    cx, cy = x + w / 2.0, y + h / 2.0
    x2 = max(ox0, min(int(round(cx - w2 / 2.0)), ox1 - w2))
    y2 = max(oy0, min(int(round(cy - h2 / 2.0)), oy1 - h2))
    crops = {}
    for key, i in (("a", a), ("b", b)):
        t = sess.transforms[i]
        m = ma if key == "a" else mb
        y0, x0 = y2 - t["y"], x2 - t["x"]
        crop = m[y0:y0 + h2, x0:x0 + w2].astype(np.float64, copy=True)
        if sess.cubes[i].mask is not None:
            # _orient_pair returns (counts, mask): we pass counts=None and
            # only want the oriented mask back.
            _, mk = _orient_pair(None, sess.cubes[i].mask, t)
            crop[~mk[y0:y0 + h2, x0:x0 + w2]] = np.nan
        crops[key] = crop
    if win is None:
        win_desc = "total counts"
    else:
        name, e, wkev = win
        win_desc = f"window {name} ({e:.3g} keV ±{wkev / 2:.3g})"
    return _ok(a=a, b=b, a_name=sess.cube_names[a], b_name=sess.cube_names[b],
               map_a=crops["a"], map_b=crops["b"],
               roi=[x2, y2, w2, h2], full_overlap=full, zoom=int(zoom),
               summary=(f"tiles {a} ({sess.cube_names[a]}) & {b} "
                        f"({sess.cube_names[b]}): overlap {full[2]}x{full[3]} px, "
                        f"showing {w2}x{h2} px at canvas ({x2},{y2}), "
                        f"zoom {zoom}x, {win_desc}"))