"""MA-XRF Mosaic Builder: scientific core and Dash UI."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xrf-mosaic")
except PackageNotFoundError:  # source-tree checkout without install
    __version__ = "0.1.0.dev0"