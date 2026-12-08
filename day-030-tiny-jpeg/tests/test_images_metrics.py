import numpy as np
import pytest

from tjpeg import images, metrics


@pytest.mark.parametrize("name", sorted(images.IMAGES))
def test_images_are_deterministic_uint8(name):
    a = images.IMAGES[name](40, 56)
    b = images.IMAGES[name](40, 56)
    assert a.dtype == np.uint8 and a.shape == (40, 56, 3)
    assert np.array_equal(a, b)


def test_scene_has_color_and_texture():
    s = images.scene(96, 128)
    assert s.std() > 30
    assert len(np.unique(s.reshape(-1, 3), axis=0)) > 1000


def test_psnr_and_bpp():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = a.copy()
    assert metrics.psnr(a, b) == float("inf")
    b[0, 0, 0] = 255
    assert metrics.mse(a, b) == pytest.approx(255**2 / 48)
    assert metrics.psnr(a, b) == pytest.approx(10 * np.log10(48))
    assert metrics.bits_per_pixel(2, a) == 1.0
