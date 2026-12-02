"""Pairwise registration on 2-D spectral features (Phase II, M1).

Pure NumPy integer x/y shift search on feature maps (total counts + keV
windows), masked multi-feature NCC, per-axis identifiability annotation.
Rotation/flip are NEVER optimized: they are the user's manual orientation,
applied before this stage (same convention as :func:`mosaic._oriented`).
No full-3D rebin per candidate, no FFT (CPU-first rule: the exhaustive local
grid measured ~0.6 s per pair on the 140x277 / 142x175 reference pair).
A high NCC is a match score, not a calibrated confidence: per-axis ridge
widths are reported so the UI can refuse to move unidentifiable axes.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import warnings

import numpy as np

from .calibration import energy_bin_edges, line_channel_range
from .mosaic import Tile, _oriented

DEFAULT_HALF_WIDTH_KEV = 0.20   # prototype-measured: good contrast on the reference pair
DEFAULT_N_WINDOWS = 3
DEFAULT_MIN_OVERLAP = 2500      # pixels of actually-acquired overlap required per candidate
DEFAULT_RIDGE_TOL = 0.05        # "within 0.05 of max" ridge width (benchmark report convention)
DEFAULT_IDENTIFIABLE_RIDGE = 9  # an axis with a ridge wider than this is 'not identifiable'


@dataclass(frozen=True)
class TileFeatures:
    """2-D float32 feature maps for one oriented tile (keys: 'total', '<c>keV')."""
    maps: dict[str, np.ndarray]
    windows: tuple[float, ...]
    half_width: float


@dataclass(frozen=True)
class PairMatch:
    """Result of one pairwise integer-shift search (no session mutation)."""
    base_xy: tuple[int, int]
    radius: int
    best: dict | None                       # top candidate (None if nothing scored)
    candidates: tuple[dict, ...]            # top-K spatially distinct, sorted by score
    baseline: dict | None                   # score at the manual position (0,0)
    axes: dict[str, dict]                   # per-axis {"identifiable", "ridge_width", "peak_shift"}
    n_scored: int
    scored_shifts: tuple[tuple[int, int], ...] = ()  # every (sx, sy) that passed overlap/validity


def _window_maps(cube: np.ndarray, m: float, q: float,
                 windows, half_width: float) -> tuple[dict[str, np.ndarray], tuple[float, ...]]:
    maps: dict[str, np.ndarray] = {}
    used = []
    d = cube.shape[-1]
    for c in windows:
        c = float(c)
        try:
            start, end = line_channel_range(c, 2 * half_width, m, q, d)
        except ValueError:
            continue  # window outside this tile's grid; pair-level selection avoids it
        maps[f"{c:.2f}keV"] = cube[:, :, start:end].sum(axis=2, dtype=np.float32)
        used.append(c)
    return maps, tuple(used)


def tile_features(cube: np.ndarray, m: float, q: float,
                  *, windows, half_width: float = DEFAULT_HALF_WIDTH_KEV) -> TileFeatures:
    """Total + per-window 2-D count maps for one ORIENTED cube (Y,X,D).

    ``cube`` must already carry the user's rot90/flip (see mosaic._oriented).
    Unacquired pixels are summed here and excluded at scoring time (mask).
    """
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError("Expected an oriented (Y,X,D) cube")
    maps = {"total": cube.sum(axis=2, dtype=np.float32)}
    win_maps, used = _window_maps(cube, m, q, windows, half_width)
    maps.update(win_maps)
    return TileFeatures(maps=maps, windows=used, half_width=half_width)


def choose_feature_windows(tiles: Sequence[Tile], *,
                           n_windows: int = DEFAULT_N_WINDOWS,
                           half_width: float = DEFAULT_HALF_WIDTH_KEV,
                           n_scan: int = 16, min_sep_kev: float = 1.0) -> tuple[float, ...]:
    """Deterministic auto-selection of keV window centres common to all tiles.

    Greedy: candidate centres on a grid over the common calibrated range,
    scored by the mean acquired-pixel spatial variance of the window sum
    across the tiles, with a minimum centre separation. Returns () when the
    common range is too small (callers then match on 'total' only).
    """
    if not tiles:
        return ()
    oriented = [_oriented(t) for t in tiles]
    edges = [energy_bin_edges(t.counts.shape[-1], t.m, t.q) for t in tiles]
    lo = max(e[0] for e in edges) + half_width
    hi = min(e[-1] for e in edges) - half_width
    if hi - lo < 0.5:
        return ()
    centres = np.linspace(lo, hi, n_scan)
    scores = []
    for c in centres:
        v = 0.0
        for (cube, mask), t in zip(oriented, tiles):
            try:
                start, end = line_channel_range(float(c), 2 * half_width, t.m, t.q, cube.shape[-1])
            except ValueError:
                scores.append(-1.0)
                break
            wsum = cube[:, :, start:end].sum(axis=2, dtype=np.float32)
            vals = wsum[mask] if mask is not None else wsum.ravel()
            v += float(vals.var()) if vals.size else 0.0
        else:
            scores.append(v)
    chosen: list[float] = []
    for c, v in sorted(zip(centres, scores), key=lambda p: -p[1]):
        if v < 0 or not chosen or all(abs(float(c) - x) >= min_sep_kev for x in chosen):
            chosen.append(float(c))
        if len(chosen) == n_windows:
            break
    return tuple(sorted(chosen))


def _overlap_slices(shape_a, shape_b, dx, dy):
    """dx,dy = B top-left relative to A. -> (ya, xa, yb, xb, area) or None."""
    ha, wa = shape_a
    hb, wb = shape_b
    x0 = max(0, dx)
    x1 = min(wa, dx + wb)
    y0 = max(0, dy)
    y1 = min(ha, dy + hb)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1), slice(y0 - dy, y1 - dy),
            slice(x0 - dx, x1 - dx), (x1 - x0) * (y1 - y0))


def _masked_ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None) -> float | None:
    """Pearson NCC on the valid pixels; None if degenerate (flat/empty)."""
    if valid is not None:
        a, b = a[valid], b[valid]
    a = a.ravel()
    b = b.ravel()
    if a.size == 0:
        return None
    a = a - a.mean()
    b = b - b.mean()
    va = float(np.dot(a, a))
    vb = float(np.dot(b, b))
    if va <= 1e-9 or vb <= 1e-9:
        return None
    return float(np.dot(a, b) / np.sqrt(va * vb))


def spectral_cosine(cube_a: np.ndarray, cube_b: np.ndarray,
                    ya, xa, yb, xb, n_samples: int = 512) -> list[float] | None:
    """Mean per-pixel sqrt(count) spectrum cosine over the overlap (finalist check).

    Square-root variance stabilization for Poisson-like counts; deterministic
    even-spaced spatial sample. A diagnostic, not a calibrated probability.
    """
    u = cube_a[ya, xa].reshape(-1, cube_a.shape[-1]).astype(np.float64)
    v = cube_b[yb, xb].reshape(-1, cube_b.shape[-1]).astype(np.float64)
    ids = np.linspace(0, min(u.shape[0], v.shape[0]) - 1,
                      min(u.shape[0], v.shape[0], n_samples), dtype=int)
    u, v = np.sqrt(u[ids]), np.sqrt(v[ids])
    norms = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    cos = np.einsum("ij,ij->i", u, v) / np.maximum(norms, 1e-12)
    if cos.size == 0:
        return None
    return [float(cos.mean()), float(cos.std()), int(cos.size)]


def match_pair(fa: TileFeatures, fb: TileFeatures, base_xy: tuple[int, int], *,
               radius: int = 32, keys: tuple[str, ...] | None = None,
               heldout_keys: tuple[str, ...] = (), mask_a: np.ndarray | None = None,
               mask_b: np.ndarray | None = None, cube_a: np.ndarray | None = None,
               cube_b: np.ndarray | None = None, min_overlap: int = DEFAULT_MIN_OVERLAP,
               distinct_px: int = 5, how_many: int = 8,
               ridge_tol: float = DEFAULT_RIDGE_TOL,
               identifiable_ridge: int = DEFAULT_IDENTIFIABLE_RIDGE) -> PairMatch:
    """Exhaustive integer-shift search around ``base_xy`` (B relative to A).

    ``fa``/``fb`` are oriented feature maps; ``mask_a``/``mask_b`` the oriented
    acquisition masks (bool, True = acquired; None = fully acquired).
    Optional full cubes enable the per-pixel spectral cosine on finalists.
    Returns a :class:`PairMatch` — pure: nothing outside is mutated.
    """
    if radius < 0:
        raise ValueError("radius must be >= 0")
    shape_a = next(iter(fa.maps.values())).shape
    shape_b = next(iter(fb.maps.values())).shape
    if any(m.shape != shape_a for m in fa.maps.values()):
        raise ValueError("Feature maps of tile A must share one (Y,X) shape")
    if any(m.shape != shape_b for m in fb.maps.values()):
        raise ValueError("Feature maps of tile B must share one (Y,X) shape")
    if keys is None:
        keys = tuple(k for k in fa.maps if k in fb.maps)
    missing = [k for k in list(keys) + list(heldout_keys) if k not in fa.maps or k not in fb.maps]
    if missing:
        raise ValueError(f"Unknown feature keys: {missing}")

    fa64 = {k: fa.maps[k].astype(np.float64) for k in keys}
    fb64 = {k: fb.maps[k].astype(np.float64) for k in keys}
    fa_hold = {k: fa.maps[k].astype(np.float64) for k in heldout_keys}
    fb_hold = {k: fb.maps[k].astype(np.float64) for k in heldout_keys}

    def _valid_at(ya, xa, yb, xb) -> np.ndarray | None:
        if mask_a is None and mask_b is None:
            return None
        valid = np.ones((ya.stop - ya.start, xa.stop - xa.start), dtype=bool)
        if mask_a is not None:
            valid &= mask_a[ya, xa]
        if mask_b is not None:
            valid &= mask_b[yb, xb]
        return valid

    rows: list[dict] = []
    scored_shifts: list[tuple[int, int]] = []
    matrix = np.full((2 * radius + 1, 2 * radius + 1), np.nan)
    base = (int(base_xy[0]), int(base_xy[1]))
    for sy in range(-radius, radius + 1):
        for sx in range(-radius, radius + 1):
            ov = _overlap_slices(shape_a, shape_b, base[0] + sx, base[1] + sy)
            if ov is None:
                continue
            ya, xa, yb, xb, n = ov
            valid = _valid_at(ya, xa, yb, xb)
            if valid is not None:
                n = int(valid.sum())
            if n < min_overlap:
                continue
            vals = [_masked_ncc(a[ya, xa], b[yb, xb], valid)
                    for a, b in zip((fa64[k] for k in keys), (fb64[k] for k in keys))]
            if any(v is None for v in vals):
                continue
            item = {"shift_xy": [sx, sy],
                    "relative_xy": [base[0] + sx, base[1] + sy],
                    "area": n, "score": float(np.mean(vals)),
                    "by_feature": {k: float(v) for k, v in zip(keys, vals)}}
            matrix[sy + radius, sx + radius] = item["score"]
            scored_shifts.append((sx, sy))
            rows.append(item)
    if not rows:
        return PairMatch(base, radius, None, (), None, {"x": _axis(None, ridge_tol, identifiable_ridge),
                                                        "y": _axis(None, ridge_tol, identifiable_ridge)}, 0, ())

    rows.sort(key=lambda r: r["score"], reverse=True)
    top: list[dict] = []
    for item in rows:
        if all(max(abs(item["shift_xy"][0] - x["shift_xy"][0]),
                   abs(item["shift_xy"][1] - x["shift_xy"][1])) > distinct_px for x in top):
            top.append(item)
            if len(top) == how_many:
                break
    best = top[0]

    # Finalist checks: withheld keV windows + full-spectrum cosine (diagnostics).
    for cand in top:
        dx, dy = cand["relative_xy"]
        ov = _overlap_slices(shape_a, shape_b, dx, dy)
        if ov is None or not heldout_keys:
            cand["heldout_score"] = None
        else:
            ya, xa, yb, xb, _ = ov
            valid = _valid_at(ya, xa, yb, xb)
            hv = [_masked_ncc(fa_hold[k][ya, xa], fb_hold[k][yb, xb], valid) for k in heldout_keys]
            cand["heldout_score"] = None if any(h is None for h in hv) else float(np.mean(hv))
        if cube_a is not None and cube_b is not None and ov is not None:
            ya, xa, yb, xb, _ = ov
            cand["spectral_cosine"] = spectral_cosine(cube_a, cube_b, ya, xa, yb, xb)
        else:
            cand["spectral_cosine"] = None

    # Per-axis identifiability: profile = max over the orthogonal axis.
    # Edge columns/rows beyond the tile are legitimately all-NaN slices.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        px = np.nanmax(matrix, axis=0)  # over sy, indexed by sx
        py = np.nanmax(matrix, axis=1)  # over sx, indexed by sy
    return PairMatch(base, radius, best, tuple(top),
                     next((r for r in rows if r["shift_xy"] == [0, 0]), None),
                     {"x": _axis(px, ridge_tol, identifiable_ridge),
                      "y": _axis(py, ridge_tol, identifiable_ridge)},
                     len(rows), tuple(scored_shifts))


def _axis(profile: np.ndarray | None, ridge_tol: float, identifiable_ridge: int) -> dict:
    """Ridge width (positions within ``ridge_tol`` of the profile max) per axis."""
    if profile is None or not np.any(np.isfinite(profile)):
        return {"identifiable": False, "ridge_width": 0, "peak_shift": None}
    peak = int(np.nanargmax(profile))
    peak_val = float(profile[peak])
    width = int(np.count_nonzero(np.isfinite(profile) & (profile >= peak_val - ridge_tol)))
    # profile is indexed [-R..R] (size 2R+1): shift value = index - R
    return {"identifiable": width <= identifiable_ridge,
            "ridge_width": width, "peak_shift": int(peak - (profile.size - 1) // 2)}


# ---------------------------------------------------------------------------
# M2: graph solve — pair constraints -> robust weighted positions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Constraint:
    """Target relative placement of tile ``j`` w.r.t. tile ``i``: after
    alignment ``p_j = p_i + (dx, dy)``. From M1: (dx, dy) = base_xy +
    best shift_xy, where base is j's start position relative to i.
    ``identifiable_*``: axes M1 could not locate carry no constraint on
    that axis (the solver must not move unidentifiable axes)."""
    i: int
    j: int
    dx: float
    dy: float
    weight: float = 1.0
    identifiable_x: bool = True
    identifiable_y: bool = True


@dataclass(frozen=True)
class RegistrationProposal:
    """Pure output of :func:`solve_positions` — applying it is a separate,
    user-confirmed step (never mutates the session)."""
    initial_positions: dict[int, tuple[int, int]]
    proposed_positions: dict[int, tuple[int, int]]
    anchor: int
    scope: str                        # 'all' | 'selected'
    accepted_edges: tuple[dict, ...]  # {"i","j","residual_px","reason"}
    rejected_edges: tuple[dict, ...]
    per_tile_quality: dict[int, dict]
    diagnostics: dict


def _solve_axis(free: list[int], s: np.ndarray, edges, w_prior: float,
                reject_px: float) -> tuple[np.ndarray, np.ndarray]:
    """One axis. ``edges``: (weight, a_local|None, b_local|None, t) rows
    ``p_b - p_a = t`` with fixed nodes folded into ``t``. Two-pass Huber
    IRLS, then a final solve without edges whose residual exceeds the gate.
    Returns (positions of ``free``, per-edge residual)."""
    n = len(free)
    s0 = np.asarray(s, dtype=float)
    rows, rhs = [], []
    for _, a_l, b_l, t in edges:
        if a_l is None and b_l is None:
            continue
        row = np.zeros(n)
        if a_l is not None:
            row[a_l] = -1.0
        if b_l is not None:
            row[b_l] = 1.0
        rows.append(row)
        rhs.append(t)
    if not rows:
        return s0.copy(), np.array([])
    A = np.asarray(rows)
    b = np.asarray(rhs, dtype=float)
    w = np.array([e[0] for e in edges], dtype=float)

    def solve(weights):
        # P = w_prior * I keeps K positive definite even with rejected edges.
        K = A.T @ (A * weights[:, None]) + w_prior * np.eye(n)
        return np.linalg.solve(K, A.T @ (weights * b) + w_prior * s0)

    v = solve(w)
    r = A @ v - b
    w = w * np.minimum(1.0, 4.0 / np.maximum(np.abs(r), 1e-9))  # Huber, c=4 px
    v = solve(w)
    r = A @ v - b
    keep = np.abs(r) <= reject_px
    if not keep.all():
        v = solve(np.where(keep, w, 0.0))
        r = A @ v - b
    return v, r


def solve_positions(positions: dict[int, tuple], constraints, *, anchor: int,
                    radius: int, scope: str = "all", selected: int | None = None,
                    prior_weight: float = 0.01,
                    reject_residual_px: float = 6.0) -> RegistrationProposal:
    """Robust weighted solve of tile positions from pair constraints.

    Anchor is fixed; scope='all' moves the anchor's connected component
    (disconnected nodes are left untouched), scope='selected' moves only
    ``selected``. Each free tile is pulled weakly toward its manual start
    (``prior_weight`` — small enough that consistent graphs still round to
    the exact integer targets); inconsistent edges are downweighted and
    then rejected, and positions are rounded to integer pixels. The
    per-tile bound ``radius`` is verified AFTER rounding; a tile that
    would leave the bound is not moved at all (no out-of-range
    corrections).
    """
    if scope not in ("all", "selected"):
        raise ValueError("scope must be 'all' or 'selected'")
    if not positions or anchor not in positions:
        raise ValueError("anchor must be a tile in positions")
    if prior_weight <= 0:
        raise ValueError("prior_weight must be > 0")
    for e in constraints:
        if e.i == e.j or e.i not in positions or e.j not in positions or e.weight <= 0:
            raise ValueError(f"invalid constraint: {e!r}")
    ids = sorted(positions)
    start = {i: np.asarray(positions[i], dtype=float) for i in ids}

    adj = {i: set() for i in ids}
    for e in constraints:
        adj[e.i].add(e.j)
        adj[e.j].add(e.i)
    seen, stack = {anchor}, [anchor]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    disconnected = sorted(set(ids) - seen)

    if scope == "selected":
        if selected is None or selected not in positions:
            raise ValueError("selected must be a tile when scope='selected'")
        free = [] if selected == anchor else [selected]
    else:
        free = sorted(seen - {anchor})
    free_idx = {i: k for k, i in enumerate(free)}

    per_edge = []  # (constraint, (a_local, b_local, t_x, t_y) per free axis)
    for e in constraints:
        t = (e.dx, e.dy)
        a_l, b_l = free_idx.get(e.i), free_idx.get(e.j)
        if a_l is None and b_l is None:
            continue  # both endpoints fixed: nothing to solve
        # Fold fixed endpoints into the row ``p_b - p_a = t``:
        #   both free:  p_b - p_a = t
        #   i fixed:    p_b = t + p_i          (row +1 on b, rhs t + start[i])
        #   j fixed:    p_a = p_j - t          (row -1 on a, rhs t - start[j])
        tx = t[0] + (start[e.i][0] if a_l is None else 0.0)
        if b_l is None:
            tx = t[0] - start[e.j][0]
        ty = t[1] + (start[e.i][1] if a_l is None else 0.0)
        if b_l is None:
            ty = t[1] - start[e.j][1]
        per_edge.append((e, a_l, b_l, tx, ty))

    sols = []
    for ax in range(2):
        edges = [(e.weight, a_l, b_l, (tx, ty)[ax])
                 for e, a_l, b_l, tx, ty in per_edge
                 if (e.identifiable_x, e.identifiable_y)[ax]]
        v, _ = _solve_axis(free, np.array([start[i][ax] for i in free]),
                           edges, prior_weight, reject_residual_px)
        sols.append(v)

    # Final per-edge residual on the solved (rounded-later) positions.
    solved = {i: start[i].copy() for i in ids}
    for k, i in enumerate(free):
        solved[i][0], solved[i][1] = sols[0][k], sols[1][k]
    accepted, rejected = [], []
    for e in constraints:
        rx = abs(solved[e.j][0] - solved[e.i][0] - e.dx) if e.identifiable_x else 0.0
        ry = abs(solved[e.j][1] - solved[e.i][1] - e.dy) if e.identifiable_y else 0.0
        resid = round(max(rx, ry), 3)
        if not (e.identifiable_x or e.identifiable_y):
            rejected.append({"i": e.i, "j": e.j, "residual_px": None,
                             "reason": "no identifiable axis"})
        elif resid > reject_residual_px:
            rejected.append({"i": e.i, "j": e.j, "residual_px": resid,
                             "reason": f"residual {resid}px > {reject_residual_px}px"})
        else:
            accepted.append({"i": e.i, "j": e.j, "residual_px": resid, "reason": None})

    proposed, quality = {}, {}
    for i in ids:
        p0 = start[i]
        pr = np.rint(solved[i]).astype(int)
        in_range = bool((np.abs(pr - p0) <= radius).all())
        if not in_range:
            pr = p0.astype(int)  # no out-of-range corrections: stay put
        proposed[i] = (int(pr[0]), int(pr[1]))
        quality[i] = {"dx": int(pr[0] - p0[0]), "dy": int(pr[1] - p0[1]),
                      "moved": bool((pr != p0.astype(int)).any()) and in_range,
                      "in_range": in_range,
                      "reason": None if in_range else "correction beyond radius"}
    return RegistrationProposal(
        initial_positions={i: (int(start[i][0]), int(start[i][1])) for i in ids},
        proposed_positions=proposed, anchor=anchor, scope=scope,
        accepted_edges=tuple(accepted), rejected_edges=tuple(rejected),
        per_tile_quality=quality,
        diagnostics={"disconnected_nodes": disconnected, "free_nodes": tuple(free)})