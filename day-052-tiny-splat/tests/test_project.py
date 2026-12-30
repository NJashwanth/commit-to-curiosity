import numpy as np
import torch

from conftest import make_camera, make_scene
from torch_ref import quat_rot
from tiny_splat.gaussians import Gaussians
from tiny_splat.project import LOW_PASS, NEAR, build_cov3d, project_gaussians


def one(mean, log_scale=(-2.0, -2.0, -2.0), quat=(1.0, 0, 0, 0)):
    sh = np.zeros((1, 16, 3))
    return Gaussians(np.array([mean], float), np.array([log_scale], float),
                     np.array([quat], float), np.array([0.0]), sh)


def test_cov3d_is_r_s2_rt():
    g = make_scene(30)
    cov, R, s = build_cov3d(g.log_scales, g.quats)
    expect = R @ (s[:, :, None] ** 2 * np.transpose(R, (0, 2, 1)))
    assert np.allclose(cov, expect)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    tR = quat_rot(torch.tensor(g.quats)).numpy()
    assert np.allclose(R, tR)


def test_mean_projects_like_the_camera(camera):
    g = make_scene(50)
    p = project_gaussians(g, camera)
    uv, z = camera.project(g.means)
    vis = p.visible
    assert np.allclose(p.mean2d[vis], uv[vis]) and np.allclose(p.depth, z)


def test_jacobian_is_derivative_of_projection(camera):
    g = one([0.3, -0.2, 0.1])
    p = project_gaussians(g, camera)
    eps = 1e-6
    t = p.t[0]
    num = np.zeros((2, 3))
    for j in range(3):
        dt = np.zeros(3)
        dt[j] = eps
        f = lambda v: np.array([camera.fx * v[0] / v[2] + camera.cx, camera.fy * v[1] / v[2] + camera.cy])
        num[:, j] = (f(t + dt) - f(t - dt)) / (2 * eps)
    assert np.allclose(p.J[0], num, atol=1e-6)


def test_ewa_matches_linearized_monte_carlo(camera):
    """A small Gaussian's projected samples have covariance ~ J W Sigma W^T J^T."""
    g = one([0.1, 0.2, 0.0], log_scale=(np.log(0.02), np.log(0.05), np.log(0.01)),
            quat=(0.9, 0.2, -0.3, 0.1))
    p = project_gaussians(g, camera)
    rng = np.random.default_rng(0)
    L = p.R[0] * p.scales[0]
    pts = g.means[0] + rng.normal(size=(200000, 3)) @ L.T
    uv, _ = camera.project(pts)
    emp = np.cov(uv.T)
    model = p.cov2d[0] - LOW_PASS * np.eye(2)
    assert np.allclose(emp, model, rtol=0.03, atol=0.003)


def test_conic_radius_and_low_pass(camera):
    g = one([0.0, 0.0, 0.0], log_scale=(-9.0, -9.0, -9.0))  # a point: only the low-pass is left
    p = project_gaussians(g, camera)
    assert np.allclose(p.cov2d[0], LOW_PASS * np.eye(2), atol=1e-6)
    assert np.allclose(p.conic[0] @ p.cov2d[0], np.eye(2))
    assert p.radius[0] == np.ceil(3 * np.sqrt(LOW_PASS + np.sqrt(0.1)))
    big = project_gaussians(one([0, 0, 0], log_scale=(-1.0, -1.0, -1.0)), camera)
    lam = np.linalg.eigvalsh(big.cov2d[0]).max()
    assert big.radius[0] == np.ceil(3 * np.sqrt(lam))


def test_behind_camera_and_near_plane(camera):
    eye = camera.center
    forward = camera.R[2]
    g = Gaussians(np.stack([eye - forward, eye + 0.5 * NEAR * forward, eye + 3 * forward]),
                  np.full((3, 3), -2.0), np.tile([1.0, 0, 0, 0], (3, 1)), np.zeros(3),
                  np.zeros((3, 16, 3)))
    p = project_gaussians(g, camera)
    assert p.visible.tolist() == [False, False, True]
    assert p.radius[0] == 0 and p.radius[1] == 0 and p.radius[2] > 0


def test_fov_clamp_flags():
    cam = make_camera(eye=(4.0, 0.0, 0.0))
    right = cam.R[0]
    g = one(list(right * 30.0))  # far outside the field of view
    p = project_gaussians(g, cam)
    assert not p.in_fov[0, 0] and p.in_fov[0, 1]
    assert np.isclose(abs(p.ratio[0, 0]), 1.3 * cam.tan_fovx)
