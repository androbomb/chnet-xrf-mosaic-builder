"""Exact orthogonal geometry and coverage-aware mean mosaicing."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .calibration import energy_bin_edges, conservative_rebin


@dataclass(frozen=True)
class Tile:
    """Raw source cube (Y,X,D), acquisition mask, calibration and position.

    Offsets x/y refer to the TOP-LEFT corner of the TRANSFORMED tile.
    Rotation is numpy.rot90 CCW on (Y,X); flips occur AFTER rotation.
    A flip_x mirrors columns; flip_y mirrors rows.
    """
    counts: np.ndarray
    mask: np.ndarray
    m: float
    q: float
    x: int = 0
    y: int = 0
    rot90: int = 0
    flip_x: bool = False
    flip_y: bool = False


@dataclass(frozen=True)
class MosaicGeometry:
    """Output-grid geometry without materializing counts (Phase-I HIGH-02).

    Same extent/depth/edge computation as :func:`merge_tiles`, shared so a
    metadata-only export can describe the mosaic without running the merge.
    ``oriented`` holds (rotated cube, mask) references — no extra copies.
    """
    height: int
    width: int
    depth: int
    origin_xy: tuple[int, int]      # global x/y of output pixel (0,0)
    energy_edges: np.ndarray        # keV, (D+1,)
    source_edges: tuple[np.ndarray, ...]  # per-input (D+1,) edges
    oriented: tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclass(frozen=True)
class MosaicResult:
    counts: np.ndarray          # uint32 (Y_f, X_f, D)
    mask: np.ndarray            # bool (Y_f, X_f)
    coverage: np.ndarray        # integer number of contributing scans per pixel
    energy_edges: np.ndarray    # keV, (D+1,)
    origin_xy: tuple[int, int]  # global x/y of output pixel (0,0)
    geometry: MosaicGeometry | None = None

    @property
    def energy(self) -> np.ndarray:
        return (self.energy_edges[:-1] + self.energy_edges[1:]) / 2


def mosaic_geometry(tiles: list[Tile] | tuple[Tile, ...]) -> MosaicGeometry:
    """Validate tiles and compute the output grid (no merge, no counts)."""
    if not tiles:
        raise ValueError("Supply at least one tile")
    for tile in tiles:
        _validate(tile)
    depth = tiles[0].counts.shape[-1]
    if any(tile.counts.shape[-1] != depth for tile in tiles):
        raise ValueError("All input cubes must have the same channel depth D")

    xs = [tile.x for tile in tiles]
    ys = [tile.y for tile in tiles]
    oriented = tuple(_oriented(tile) for tile in tiles)
    min_x, min_y = min(xs), min(ys)
    max_x = max(tile.x + cube.shape[1] for tile, (cube, _) in zip(tiles, oriented))
    max_y = max(tile.y + cube.shape[0] for tile, (cube, _) in zip(tiles, oriented))
    width, height = max_x - min_x, max_y - min_y
    source_edges = tuple(energy_bin_edges(depth, tile.m, tile.q) for tile in tiles)
    energy_edges = np.linspace(min(e[0] for e in source_edges),
                               max(e[-1] for e in source_edges), depth + 1)
    return MosaicGeometry(height, width, depth, (min_x, min_y),
                          energy_edges, source_edges, oriented)


def _oriented(tile: Tile) -> tuple[np.ndarray, np.ndarray]:
    cube = np.rot90(tile.counts, tile.rot90, axes=(0, 1))
    mask = np.rot90(tile.mask, tile.rot90)
    if tile.flip_x:
        cube, mask = np.flip(cube, axis=1), np.flip(mask, axis=1)
    if tile.flip_y:
        cube, mask = np.flip(cube, axis=0), np.flip(mask, axis=0)
    return cube, mask


def _validate(tile: Tile) -> None:
    c = np.asarray(tile.counts)
    mask = np.asarray(tile.mask)
    if c.ndim != 3 or 0 in c.shape:
        raise ValueError("Each tile must be a non-empty (Y,X,D) cube")
    if mask.shape != c.shape[:2] or mask.dtype != np.dtype('bool'):
        raise ValueError("Mask must be bool with shape (Y,X)")
    if not isinstance(tile.rot90, int) or tile.rot90 not in range(4):
        raise ValueError("rot90 must be 0, 1, 2 or 3")
    if not isinstance(tile.x, int) or not isinstance(tile.y, int):
        raise ValueError("Pixel offsets x/y must be integers")
    if not isinstance(tile.flip_x, bool) or not isinstance(tile.flip_y, bool):
        raise ValueError("Flip flags must be booleans")
    energy_bin_edges(c.shape[-1], tile.m, tile.q)
    if not np.issubdtype(c.dtype, np.number) or np.iscomplexobj(c):
        raise ValueError("Cube must contain real numeric counts")
    if not np.all(np.isfinite(c)) or np.any(c < 0) or np.any(c > 2**53):
        raise ValueError("Counts must be finite, nonnegative and <= 2**53")


def merge_tiles(tiles: list[Tile] | tuple[Tile, ...], *,
                max_working_bytes: int = 2 * 1024**3,
                acc_budget_bytes: int = 256 * 1024 * 1024) -> MosaicResult:
    """Make a finite-size reference mosaic with BOUNDED working memory.

    Common energy grid = union of source bin extents with exactly D bins.
    Individual floating-point rebinning conserves the spectral sums; the
    final mean and round-half-up do not conserve the total count in general.

    Memory model (2026-12-02, Phase-I audit HIGH-01): the cap bounds the
    MATERIALIZED output (uint32 counts + uint32 coverage) + one row-band of
    the float64 accumulator + the worst-case rebin slice temporaries (two
    float64 copies of one band slice). The rebin runs on the band's rows
    only — it is per-pixel along the energy axis — so those temporaries are
    band-sized, not whole-cube. The 2 GiB default reflects that honest
    accounting (the 1 GiB pre-audit default let mosaics through whose real
    peak working data exceeded it).
    """
    geom = mosaic_geometry(tiles)
    height, width, depth = geom.height, geom.width, geom.depth
    # Minimum working data = materialized uint32 output (counts + coverage)
    # + one row-band (float64 acc + uint32 coverage) + the worst-case rebin
    # slice temporaries (two float64 copies of `rows x width x depth`).
    band_rows = max(1, min(height, acc_budget_bytes // (width * depth * 8)))
    rows = min(height, band_rows)
    est = (height * width * (depth * 4 + 4)
           + rows * width * (depth * 24 + 4))
    if est > max_working_bytes:
        raise MemoryError(
            f"Estimated minimum working data {est} bytes exceeds cap; the "
            f"materialized mosaic (uint32 counts + coverage) alone needs "
            f"{(height * width * depth * 4 + height * width * 4) // (1024 * 1024)} MiB")

    source_edges = list(geom.source_edges)
    target = geom.energy_edges
    counts = np.zeros((height, width, depth), dtype=np.uint32)
    coverage = np.zeros((height, width), dtype=np.uint32)
    oriented = geom.oriented
    min_x, min_y = geom.origin_xy

    for r0 in range(0, height, band_rows):
        r1 = min(r0 + band_rows, height)
        acc = np.zeros((r1 - r0, width, depth), dtype=np.float64)
        cov = np.zeros((r1 - r0, width), dtype=np.uint32)
        for tile, (cube, mask), edges in zip(tiles, oriented, source_edges):
            h, w, _ = cube.shape
            y0 = tile.y - min_y  # tile top row in output coordinates
            if y0 >= r1 or y0 + h <= r0:
                continue  # tile does not touch this band
            # Only measured pixels contribute; a measured pixel with 0
            # counts contributes to the denominator exactly like any other.
            a0 = max(r0, y0) - r0            # first output row of the overlap, band-local
            s0 = max(r0, y0) - y0            # same row, tile-local
            a1 = a0 + (min(r1, y0 + h) - max(r0, y0))
            s1 = s0 + (a1 - a0)
            col = slice(tile.x - min_x, tile.x - min_x + w)
            # Rebin only this band's rows: the rebin is per-pixel along the
            # energy axis, so a row slice rebins exactly like the whole
            # cube sliced afterwards (Phase-I HIGH-01).
            rebinned = conservative_rebin(cube[s0:s1], edges, target)
            # mask rows: (rows, w) -> (rows, w, 1) so the per-pixel mask
            # broadcasts over the DEPTH axis. In-place on our own rebin
            # output (x*1.0 == x, x*0.0 == 0.0, exact) to avoid a
            # band-sized product temporary.
            rebinned *= mask[s0:s1, ..., None]
            acc[a0:a1, col] += rebinned
            cov[a0:a1, col] += mask[s0:s1].astype(np.uint32)
        acquired = cov > 0
        # In-place mean + round-half-up for nonnegative counts; unacquired
        # pixels stay 0. Avoids the whole-band average/rounded temporaries.
        np.divide(acc, cov[..., None], out=acc, where=acquired[..., None])
        acc += 0.5
        np.floor(acc, out=acc)
        if np.any(acc > np.iinfo(np.uint32).max):
            raise OverflowError("Final mosaic exceeds uint32; choose a wider writer/schema")
        counts[r0:r1] = acc.astype(np.uint32)
        coverage[r0:r1] = cov

    acquired_all = coverage > 0
    return MosaicResult(counts, acquired_all, coverage, target,
                        (min_x, min_y), geom)
