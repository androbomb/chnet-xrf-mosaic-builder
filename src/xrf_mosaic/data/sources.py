"""Safe, metadata-free local file discovery for MA-XRF mosaicing."""
from pathlib import Path

SUPPORTED_SUFFIXES = (".npz", ".h5", ".hdf5", ".ome.tif", ".ome.tiff", ".fits", ".fit")


def is_supported_file(path: str | Path) -> bool:
    return Path(path).name.lower().endswith(SUPPORTED_SUFFIXES)


def discover_local(directory: str | Path) -> list[Path]:
    """List eligible regular files (non-recursive) without opening them."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    return sorted((p for p in root.iterdir()
                   if p.is_file() and not p.is_symlink() and is_supported_file(p)),
                  key=lambda p: p.name.casefold())
