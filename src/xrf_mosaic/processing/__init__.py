"""Pure NumPy reference algorithms (no Dash imports)."""
from .mosaic import Tile, MosaicGeometry, MosaicResult, merge_tiles, mosaic_geometry
from .registration import (
    Constraint,
    PairMatch,
    RegistrationProposal,
    TileFeatures,
    choose_feature_windows,
    match_pair,
    solve_positions,
    tile_features,
)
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
    "PairMatch",
    "TileFeatures",
    "choose_feature_windows",
    "match_pair",
    "solve_positions",
    "Constraint",
    "RegistrationProposal",
    "tile_features",
    "energy_bin_edges",
    "conservative_rebin",
    "CalibrationFit",
    "fit_calibration",
    "fit_energy_grid",
    "line_channel_range",
    "parse_calibration_point",
    "parse_decimal",
]
