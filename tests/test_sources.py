import pytest

from xrf_mosaic.data import discover_local, is_supported_file


def test_extensions_case_insensitive():
    for name in ["A.NPZ", "a.H5", "a.hdf5", "b.ome.TIFF", "b.ome.tif", "c.FITS", "d.fit"]:
        assert is_supported_file(name)
    for name in ["data.tif", "abc.txt", "abc.fits.zip", ".env", "a.png"]:
        assert not is_supported_file(name)


def test_discover_is_nonrecursive_and_skips_symlinks(tmp_path):
    (tmp_path / "b.ome.tiff").write_bytes(b"not opened")
    (tmp_path / "a.npz").write_bytes(b"not opened")
    (tmp_path / "c.png").write_bytes(b"unused")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.h5").write_bytes(b"skip")
    (tmp_path / "z.h5").symlink_to(tmp_path / "a.npz")
    assert [p.name for p in discover_local(tmp_path)] == ["a.npz", "b.ome.tiff"]


def test_missing_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        discover_local(tmp_path / "missing")
