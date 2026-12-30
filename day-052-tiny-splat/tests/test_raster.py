import numpy as np

from conftest import make_camera, make_scene
from tiny_splat.gaussians import Gaussians, inverse_sigmoid
from tiny_splat.raster import ALPHA_MAX, composite_tile, render
from tiny_splat.sh import rgb_to_sh


def stack_on_axis(cam, depths, colors, opacities, log_scale=-1.0):
    """Gaussians on the camera's optical axis at the given depths."""
    n = len(depths)
    means = cam.center + np.outer(depths, cam.R[2])
    sh = np.zeros((n, 16, 3))
    sh[:, 0] = rgb_to_sh(np.asarray(colors, float))
    return Gaussians(means, np.full((n, 3), log_scale), np.tile([1.0, 0, 0, 0], (n, 1)),
                     inverse_sigmoid(np.asarray(opacities, float)), sh)


def center_pixel(img):
    h, w = img.shape[:2]
    return img[h // 2, w // 2]


def test_empty_scene_is_background():
    cam = make_camera()
    g = stack_on_axis(cam, [], np.zeros((0, 3)), [])
    r = render(g, cam, background=(0.2, 0.4, 0.6))
    assert np.allclose(r.image, [0.2, 0.4, 0.6]) and np.allclose(r.alpha, 0)


def test_single_gaussian_center_pixel():
    cam = make_camera(w=33, h=33, fx=30, fy=30)
    g = stack_on_axis(cam, [3.0], [[1.0, 0.0, 0.0]], [0.7], log_scale=0.0)
    img = render(g, cam, background=(0, 0, 1)).image
    # the center pixel's offset from the mean is (0.5, 0.5) px, so G is just below 1
    p = render(g, cam).proj
    d = np.array([16.5, 16.5]) - p.mean2d[0]
    G = np.exp(-0.5 * d @ p.conic[0] @ d)
    a = 0.7 * G
    assert np.allclose(center_pixel(img), [a, 0, 1 - a])


def test_front_to_back_order():
    cam = make_camera(w=17, h=17, fx=20, fy=20)
    g = stack_on_axis(cam, [5.0, 2.0], [[0, 0, 1.0], [1.0, 0, 0]], [0.9, 0.9], log_scale=0.5)
    c = center_pixel(render(g, cam, background=(0, 0, 0)).image)
    assert c[0] > 0.85 and c[2] < 0.15  # red is in front even though it is listed second


def test_alpha_clamp():
    cam = make_camera(w=17, h=17, fx=20, fy=20)
    g = stack_on_axis(cam, [3.0], [[0, 0, 0]], [0.99999], log_scale=1.0)
    c = center_pixel(render(g, cam, background=(1, 1, 1)).image)
    assert np.allclose(c, 1 - ALPHA_MAX, atol=1e-3)


def test_faint_gaussians_are_skipped():
    cam = make_camera(w=17, h=17, fx=20, fy=20)
    g = stack_on_axis(cam, [3.0], [[0, 0, 0]], [0.5 / 255], log_scale=1.0)
    assert np.allclose(render(g, cam).image, 1.0)


def test_early_termination():
    pix = np.array([[0.0, 0.0]])
    k = 6
    mean2d = np.zeros((k, 2))
    conic = np.tile(np.eye(2), (k, 1, 1))
    opacity = np.full(k, 0.99)
    colors = np.eye(3)[np.arange(k) % 3]
    out = composite_tile(pix, mean2d, conic, opacity, colors)
    # T after two at 0.99 is 1e-4 exactly, which is kept; the third would go below
    assert out["valid"][0].tolist() == [True, True, False, False, False, False]
    assert np.isclose(out["T_final"][0], 0.01 * 0.01)
    assert np.allclose(out["color"][0], [0.99, 0.01 * 0.99, 0])


def test_render_shapes_and_alpha(scene, camera):
    r = render(scene, camera, sh_degree=2)
    assert r.image.shape == (camera.height, camera.width, 3)
    assert r.alpha.min() >= 0 and r.alpha.max() <= 1
    assert np.isfinite(r.image).all()


def test_float32_matches_float64(scene, camera):
    a = render(scene, camera).image
    b = render(scene, camera, dtype=np.float32, keep=True)
    assert np.abs(a - b.image).max() < 1e-4
    assert len(b.tiles) > 0
