from importlib.metadata import version

from xrf_mosaic import __version__


def test_version_matches_distribution():
    assert __version__ == version("xrf-mosaic")