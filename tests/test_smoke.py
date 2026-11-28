from xrf_mosaic import __version__


def test_package_has_explicit_dev_version():
    assert __version__ == "0.1.0.dev0"
