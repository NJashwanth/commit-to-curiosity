"""Every parameter's gradient through the full pipeline against torch.autograd."""

import numpy as np
import pytest
import torch

from conftest import make_camera, make_scene
from torch_ref import quat_rot, render_ref
from tiny_splat.backward import render_backward, rotmat_backward
from tiny_splat.raster import render

PARAMS = ("means", "log_scales", "quats", "opacity_logits", "sh")


def rel_err(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)


def autograd(g, cam, degree, weights, bg=(1.0, 1.0, 1.0)):
    p = {k: torch.tensor(v, requires_grad=True) for k, v in g.params().items()}
    img = render_ref(p, cam, degree, bg)
    (img * torch.tensor(weights)).sum().backward()
    return {k: p[k].grad.numpy() for k in PARAMS}


@pytest.mark.parametrize("seed", range(6))
def test_all_gradients_match_autograd(seed):
    rng = np.random.default_rng(200 + seed)
    g = make_scene(n=60 + 30 * seed, seed=seed + 20, spread=1.1)
    eye = rng.normal(size=3)
    cam = make_camera(eye=3.2 * eye / np.linalg.norm(eye), w=36, h=30, fx=33.0, fy=35.0)
    degree = seed % 4
    r = render(g, cam, sh_degree=degree)
    weights = rng.normal(size=r.image.shape)
    ours = render_backward(weights, g, cam, r)
    ref = autograd(g, cam, degree, weights)
    for k in PARAMS:
        assert rel_err(ours[k], ref[k]) < 1e-4, k
        assert rel_err(ours[k], ref[k]) < 1e-9, k   # in fact they agree to rounding


def test_gradients_with_clamped_fov_and_culled_gaussians():
    cam = make_camera(eye=(1.6, 0.2, 0.4), w=30, h=30, fx=25.0, fy=25.0)
    g = make_scene(n=150, seed=7, spread=2.0)
    r = render(g, cam)
    assert (~r.proj.in_fov).any() and (~r.proj.visible).any()
    w = np.random.default_rng(1).normal(size=r.image.shape)
    ours = render_backward(w, g, cam, r)
    ref = autograd(g, cam, 3, w)
    for k in PARAMS:
        assert rel_err(ours[k], ref[k]) < 1e-9, k
    culled = ~r.proj.visible
    assert np.all(ours["log_scales"][culled] == 0)


def test_rotmat_backward():
    rng = np.random.default_rng(3)
    q = rng.normal(size=(20, 4))
    up = rng.normal(size=(20, 3, 3))
    tq = torch.tensor(q, requires_grad=True)
    (quat_rot(tq) * torch.tensor(up)).sum().backward()
    assert np.allclose(rotmat_backward(up, q), tq.grad.numpy())


def test_float32_training_gradients_are_close(scene, camera):
    r64 = render(scene, camera)
    r32 = render(scene, camera, keep=True, dtype=np.float32)
    w = np.random.default_rng(0).normal(size=r64.image.shape)
    a = render_backward(w, scene, camera, r64)
    b = render_backward(w, scene, camera, r32)
    for k in PARAMS:
        assert rel_err(b[k], a[k]) < 1e-3, k


def test_means_gradient_matches_finite_difference(scene, camera):
    """Moving the Gaussian with the largest screen-space gradient changes the loss as predicted."""
    r = render(scene, camera)
    w = np.random.default_rng(5).normal(size=r.image.shape)
    grads = render_backward(w, scene, camera, r)
    i = int(np.argmax(np.linalg.norm(grads["mean2d"], axis=1)))
    # shift the 3D mean along the camera x axis so that only u changes, to first order
    z = r.proj.t[i, 2]
    eps = 1e-5
    shift = camera.R[0] * eps * z / camera.fx
    gp, gm = scene.copy(), scene.copy()
    gp.means[i] += shift
    gm.means[i] -= shift
    lp = np.sum(render(gp, camera).image * w)
    lm = np.sum(render(gm, camera).image * w)
    total = grads["means"][i] @ shift * 2
    assert np.isclose((lp - lm), total, rtol=1e-4)
