import numpy as np
import pytest

from xrf_mosaic.processing import Tile, merge_tiles


def tile(values, *, x=0, y=0, rot90=0, flip_x=False, flip_y=False, mask=None, m=1., q=.5):
    cube = np.asarray(values, dtype=np.uint32)[..., None]
    if mask is None:
        mask = np.ones(cube.shape[:2], dtype=bool)
    return Tile(cube, np.asarray(mask, dtype=bool), m, q, x, y, rot90, flip_x, flip_y)


def test_rotations_non_square_orientation():
    values = [[1, 2, 3], [4, 5, 6]]
    result = merge_tiles([tile(values, rot90=1)])
    np.testing.assert_array_equal(result.counts[..., 0], [[3, 6], [2, 5], [1, 4]])
    np.testing.assert_array_equal(merge_tiles([tile(values, rot90=2)]).counts[..., 0],
                                  [[6, 5, 4], [3, 2, 1]])
    np.testing.assert_array_equal(merge_tiles([tile(values, rot90=3)]).counts[..., 0],
                                  [[4, 1], [5, 2], [6, 3]])


def test_flips_applied_after_rotation():
    values = [[1, 2, 3], [4, 5, 6]]
    np.testing.assert_array_equal(merge_tiles([tile(values, flip_x=True)]).counts[..., 0],
                                  [[3, 2, 1], [6, 5, 4]])
    np.testing.assert_array_equal(merge_tiles([tile(values, flip_y=True)]).counts[..., 0],
                                  [[4, 5, 6], [1, 2, 3]])
    np.testing.assert_array_equal(merge_tiles([tile(values, rot90=1, flip_x=True)]).counts[..., 0],
                                  [[6, 3], [5, 2], [4, 1]])


def test_negative_offsets_union_and_gaps():
    result = merge_tiles([tile([[4, 5]], x=-2, y=-1), tile([[9]], x=1, y=1)])
    assert result.origin_xy == (-2, -1)
    assert result.counts.shape == (3, 4, 1)
    assert result.counts[0, 0, 0] == 4
    assert result.counts[0, 1, 0] == 5
    assert result.counts[2, 3, 0] == 9
    assert result.counts[1, 1, 0] == 0
    assert not result.mask[1, 1]
    assert result.coverage[1, 1] == 0


def test_overlap_means_only_measured_pixels():
    first = tile([[0]], mask=[[True]])
    second = tile([[101]], mask=[[True]])
    third = tile([[1000]], mask=[[False]])
    result = merge_tiles([first, second, third])
    assert result.coverage[0, 0] == 2
    assert result.mask[0, 0]
    assert result.counts[0, 0, 0] == 51  # 50.5 half-up, not bankers rounding


def test_ignored_unmeasured_pixel_not_writing_junk():
    result = merge_tiles([tile([[900]], mask=[[False]])])
    assert result.counts[0, 0, 0] == 0
    assert result.coverage[0, 0] == 0
    assert not result.mask[0, 0]


def test_mosaic_invariant_to_tile_order():
    a = tile([[3, 5], [7, 9]], x=-1)
    b = tile([[2, 4], [6, 8]], x=0)
    ab = merge_tiles([a, b])
    ba = merge_tiles([b, a])
    np.testing.assert_array_equal(ab.counts, ba.counts)
    np.testing.assert_array_equal(ab.coverage, ba.coverage)


def test_reject_wrong_shape_depth_and_mask():
    with pytest.raises(ValueError, match="depth"):
        merge_tiles([tile([[1]]), Tile(np.ones((1, 1, 2)), np.ones((1, 1), bool), 1, 0)])
    with pytest.raises(ValueError, match="Mask"):
        merge_tiles([Tile(np.ones((1, 1, 1)), np.ones((1, 2), bool), 1, 0)])


def test_reject_noninteger_offsets():
    with pytest.raises(ValueError, match="integers"):
        merge_tiles([tile([[1]], x=0.4)])


def test_memory_cap():
    with pytest.raises(MemoryError, match="cap"):
        merge_tiles([tile([[1, 2], [3, 4]])], max_working_bytes=1)


def test_memory_cap_counts_rebin_temporaries():
    # HIGH-01: output + one accumulator band fit under the cap, but the
    # per-band rebin temporaries do not — the preflight must fail BEFORE
    # allocating them, so the cap is an honest bound on working data.
    t = Tile(np.zeros((64, 64, 100), dtype=np.int32), np.ones((64, 64), bool), 1., 0.)
    with pytest.raises(MemoryError, match="cap"):
        merge_tiles([t], max_working_bytes=2 * 1024**2, acc_budget_bytes=1024**2)


def test_reject_uint32_overflow():
    too_large = np.array([[[2**32]]], dtype=np.uint64)
    t = Tile(too_large, np.ones((1,1), bool), 1., 0.5)
    with pytest.raises(OverflowError, match="uint32"):
        merge_tiles([t])


def test_same_grid_no_change_to_single_tile_counts():
    raw = np.arange(2*3*8, dtype=np.uint32).reshape(2,3,8)
    t = Tile(raw, np.ones((2,3), bool), 0.005, -0.02)
    out = merge_tiles([t])
    np.testing.assert_array_equal(out.counts, raw)
