import itertools

import numpy as np
import pytest

from conftest import pillow_decode, pillow_encode, textured
from tjpeg import encoder
from tjpeg.images import scene
from tjpeg.metrics import psnr

PILLOW_SUB = {"444": 0, "422": 1, "420": 2}
SIZES = [(1, 1), (7, 9), (16, 16), (17, 33), (45, 61), (100, 3)]


@pytest.mark.parametrize("h,w", SIZES)
@pytest.mark.parametrize("sub", sorted(PILLOW_SUB))
def test_baseline_is_byte_identical_to_pillow(h, w, sub):
    a = textured(h, w, seed=h * w)
    for q in (1, 10, 50, 75, 95, 100):
        assert encoder.encode(a, q, sub) == pillow_encode(a, quality=q, subsampling=PILLOW_SUB[sub])


@pytest.mark.parametrize("h,w", SIZES)
def test_optimized_progressive_and_restarts_are_byte_identical(h, w):
    a = textured(h, w, seed=7)
    modes = [
        ({"optimize": True}, {"optimize": True}),
        ({"progressive": True}, {"progressive": True}),
        ({"restart_interval": 2}, {"restart_marker_blocks": 2}),
        ({"optimize": True, "restart_interval": 3}, {"optimize": True, "restart_marker_blocks": 3}),
        ({"progressive": True, "restart_interval": 1}, {"progressive": True, "restart_marker_blocks": 1}),
    ]
    for (ours, theirs), sub, q in itertools.product(modes, PILLOW_SUB, (5, 80, 100)):
        got = encoder.encode(a, q, sub, **ours)
        assert got == pillow_encode(a, quality=q, subsampling=PILLOW_SUB[sub], **theirs), (ours, sub, q)


def test_grayscale_is_byte_identical():
    g = scene(40, 52)[:, :, 1]
    for kw in ({}, {"optimize": True}, {"progressive": True}):
        assert encoder.encode(g, 70, **kw) == pillow_encode(g, quality=70, **kw)
    assert encoder.encode(g[:, :, None], 70) == encoder.encode(g, 70)


def test_scene_at_default_settings():
    a = scene(96, 128)
    data = encoder.encode(a)
    assert data == pillow_encode(a)
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    assert psnr(a, pillow_decode(data)) > 30


@pytest.mark.parametrize("sub", ["440", "411"])
def test_other_sampling_factors_make_valid_files(sub):
    a = scene(48, 72)
    back = pillow_decode(encoder.encode(a, 90, sub))
    assert back.shape == a.shape and psnr(a, back) > 28


def test_progressive_scripts():
    color = encoder.simple_progression(3)
    assert len(color) == 10 and color[0] == encoder.Scan((0, 1, 2), 0, 0, 0, 1)
    gray = encoder.simple_progression(1)
    assert [(s.ss, s.se, s.ah, s.al) for s in gray] == [
        (0, 0, 0, 1), (1, 5, 0, 2), (6, 63, 0, 2), (1, 63, 2, 1), (0, 0, 1, 0), (1, 63, 1, 0),
    ]


def test_long_zero_runs_and_eob_runs():
    flat = np.full((64, 512, 3), 128, dtype=np.uint8)
    flat[::16, ::16] = 255  # isolated dots: mostly empty blocks, some long runs
    for kw in ({}, {"progressive": True}, {"optimize": True}):
        assert encoder.encode(flat, 95, "444", **kw) == pillow_encode(flat, quality=95, subsampling=0, **kw)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="uint8"):
        encoder.encode(np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="grayscale or"):
        encoder.encode(np.zeros((8, 8, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="subsampling"):
        encoder.encode(np.zeros((8, 8, 3), dtype=np.uint8), subsampling="400")
    with pytest.raises(ValueError, match="dimensions"):
        encoder.encode(np.zeros((0, 8), dtype=np.uint8))
