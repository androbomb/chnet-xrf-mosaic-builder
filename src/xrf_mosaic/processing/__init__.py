"""Pure NumPy reference algorithms (no Dash imports)."""
from .mosaic import Tile, MosaicGeometry, MosaicResult, merge_tiles, mosaic_geometry
from .calibration import (
    CalibrationFit,
    energy_bin_edges,
    conservative_rebin,
    fit_calibration,
    fit_energy_grid,
    line_channel_range,
    parse_calibration_point,
    parse_decimal,
)

__all__ = [
    "Tile",
    "MosaicGeometry",
    "MosaicResult",
    "merge_tiles",
    "mosaic_geometry",
    "energy_bin_edges",
    "conservative_rebin",
    "CalibrationFit",
    "fit_calibration",
    "fit_energy_grid",
    "line_channel_range",
    "parse_calibration_point",
    "parse_decimal",
]
