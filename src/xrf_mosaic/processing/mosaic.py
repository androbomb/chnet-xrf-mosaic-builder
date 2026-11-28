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
class MosaicResult:
    counts: np.ndarray          # uint32 (Y_f, X_f, D)
    mask: np.ndarray            # bool (Y_f, X_f)
    coverage: np.ndarray        # integer number of contributing scans per pixel
    energy_edges: np.ndarray    # keV, (D+1,)
    origin_xy: tuple[int, int]  # global x/y of output pixel (0,0)

    @property
    def energy(self) -> np.ndarray:
        return (self.energy_edges[:-1] + self.energy_edges[1:]) / 2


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
                max_working_bytes: int = 1_073_741_824) -> MosaicResult:
    """Make a finite-size reference mosaic. Not a streaming large-file writer.

    Common energy grid = union of source bin extents with exactly D bins.
    Individual floating-point rebinning conserves the spectral sums; the
    final mean and round-half-up do not conserve the total count in general.
    """
    if not tiles:
        raise ValueError("Supply at least one tile")
    for tile in tiles:
        _validate(tile)
    depth = tiles[0].counts.shape[-1]
    if any(tile.counts.shape[-1] != depth for tile in tiles):
        raise ValueError("All input cubes must have the same channel depth D")

    xs = [tile.x for tile in tiles]
    ys = [tile.y for tile in tiles]
    oriented = [_oriented(tile) for tile in tiles]
    min_x, min_y = min(xs), min(ys)
    max_x = max(tile.x + cube.shape[1] for tile, (cube, _) in zip(tiles, oriented))
    max_y = max(tile.y + cube.shape[0] for tile, (cube, _) in zip(tiles, oriented))
    width, height = max_x - min_x, max_y - min_y
    # Float64 accumulator + float64 rebin scratch + uint32 output + coverage.
    est = height * width * depth * (8 + 8 + 4) + height * width * 4
    if est > max_working_bytes:
        raise MemoryError(f"Estimated minimum working data {est} bytes exceeds cap; use chunked M3 writer")

    source_edges = [energy_bin_edges(depth, tile.m, tile.q) for tile in tiles]
    target = np.linspace(min(e[0] for e in source_edges),
                         max(e[-1] for e in source_edges), depth + 1)
    acc = np.zeros((height, width, depth), dtype=np.float64)
    coverage = np.zeros((height, width), dtype=np.uint32)

    for tile, (cube, mask), edges in zip(tiles, oriented, source_edges):
        h, w, _ = cube.shape
        row = slice(tile.y - min_y, tile.y - min_y + h)
        col = slice(tile.x - min_x, tile.x - min_x + w)
        # Only measured pixels contribute; a measured pixel with 0 counts
        # contributes to the denominator exactly like any other measured pixel.
        rebinned = conservative_rebin(cube, edges, target)
        acc[row, col] += rebinned * mask[..., None]
        coverage[row, col] += mask.astype(np.uint32)

    acquired = coverage > 0
    average = np.zeros_like(acc)
    np.divide(acc, coverage[..., None], out=average, where=acquired[..., None])
    # Round-half-up for nonnegative counts; avoid uint32 overflow/wraparound.
    rounded = np.floor(average + 0.5)
    if np.any(rounded > np.iinfo(np.uint32).max):
        raise OverflowError("Final mosaic exceeds uint32; choose a wider writer/schema")
    result = rounded.astype(np.uint32)
    return MosaicResult(result, acquired, coverage, target, (min_x, min_y))
