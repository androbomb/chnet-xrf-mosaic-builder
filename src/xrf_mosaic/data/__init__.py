"""Input discovery and four-format readers (M1). WebDAV access in ``.webdav``."""
import json
from pathlib import Path

from .readers import MAX_CUBE_BYTES, XrfCube, load_cube, to_tile, validate_cube_array
from .sources import discover_local, is_supported_file
from .webdav import WebdavEntry, fetch_file, list_directory

__all__ = [
    "MAX_CUBE_BYTES",
    "XrfCube",
    "WebdavEntry",
    "discover_local",
    "fetch_file",
    "is_supported_file",
    "list_directory",
    "load_cube",
    "load_xrf_lines",
    "to_tile",
    "validate_cube_array",
]


def load_xrf_lines() -> list[dict[str, str | float]]:
    """CHNet XRF line energies: list of {"element": "<El> (Kx)", "value": keV}.

    Vendored from xrf_visualizer (MIT, (c) 2026 Alessandro Bombini).
    """
    return json.loads((Path(__file__).parent / "XRFlines.json").read_text())