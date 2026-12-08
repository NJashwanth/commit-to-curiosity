import numpy as np
import pytest

from tjpeg import color


def test_primaries_convert_like_libjpeg():
    rgb = np.array([[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    y, cb, cr = color.rgb_to_ycbcr(rgb)
    assert y.tolist() == [[0, 255, 76, 150, 29]]
    assert cb.tolist() == [[128, 128, 85, 44, 255]]
    assert cr.tolist() == [[128, 128, 255, 21, 107]]
    assert max(cb.max(), cr.max()) <= 255


def test_round_trip_error_is_small(rng):
    rgb = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    back = color.ycbcr_to_rgb(*color.rgb_to_ycbcr(rgb))
    assert np.abs(back.astype(int) - rgb).max() <= 3


def test_pad_edges_repeats_and_crops():
    p = np.arange(6).reshape(2, 3)
    assert color.pad_edges(p, 3, 4).tolist() == [[0, 1, 2, 2], [3, 4, 5, 5], [3, 4, 5, 5]]
    assert color.pad_edges(p, 2, 3) is p
    assert color.pad_edges(p, 1, 2).tolist() == [[0, 1]]


def test_downsample_uses_ordered_dither_bias():
    p = np.array([[0, 1, 0, 1]])
    assert color.downsample(p, 2, 1).tolist() == [[0, 1]]  # biases 0 then 1
    p = np.array([[0, 1, 0, 1], [0, 0, 0, 0]])
    assert color.downsample(p, 2, 2).tolist() == [[0, 0]]  # (1+1)>>2, (1+2)>>2
    p = np.array([[1, 1, 1, 1], [1, 1, 1, 1]])
    assert color.downsample(p, 2, 2).tolist() == [[1, 1]]
    assert color.downsample(p, 1, 1).tolist() == p.tolist()


def test_box_downsample_for_other_factors():
    p = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    assert color.downsample(p, 4, 1).tolist() == [[2], [6]]  # (6 + 2) // 4, (22 + 2) // 4
    assert color.downsample(p, 1, 2).tolist() == [[2, 3, 4, 5]]


def test_fancy_upsampling_formulas():
    c = np.array([[0, 100, 200]])
    up = color.upsample(c, 2, 1)
    # out[2j] = (3x[j] + x[j-1] + 1) >> 2 and out[2j+1] = (3x[j] + x[j+1] + 2) >> 2
    assert up.tolist() == [[0, 25, 75, 125, 175, 200]]
    c = np.array([[0], [100]])
    assert color.upsample(c, 1, 2).tolist() == [[0], [25], [75], [100]]


def test_fancy_h2v2_is_a_triangle_filter():
    c = np.array([[0, 0, 0], [0, 160, 0], [0, 0, 0]])
    up = color.upsample(c, 2, 2)
    assert up.shape == (6, 6)
    # the four samples nearest the bright input get 9/16 of it
    assert up[2:4, 2:4].tolist() == [[90, 90], [90, 90]]
    assert up[0, 0] == 0


@pytest.mark.parametrize("hf,vf", [(2, 1), (2, 2), (4, 1), (1, 1)])
def test_constant_planes_stay_constant(hf, vf):
    c = np.full((5, 7), 77)
    assert np.all(color.upsample(c, hf, vf) == 77)
    assert color.upsample(c, hf, vf).shape == (5 * vf, 7 * hf)


def test_narrow_planes_and_no_fancy_use_box():
    c = np.array([[10, 20]])
    assert color.upsample(c, 2, 2).tolist() == [[10, 10, 20, 20], [10, 10, 20, 20]]
    c = np.array([[10, 20, 30]])
    assert color.upsample(c, 2, 1, fancy=False).tolist() == [[10, 10, 20, 20, 30, 30]]
