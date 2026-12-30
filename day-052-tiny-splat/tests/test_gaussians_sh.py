import numpy as np
import pytest
import torch

from torch_ref import quat_rot, sh_basis
from tiny_splat import sh
from tiny_splat.gaussians import (Gaussians, inverse_sigmoid, knn_mean_sq_dist,
                                  quat_to_rotmat, random_init, sigmoid)


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def test_quaternion_rotations():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 4))
    R = quat_to_rotmat(q)
    assert np.allclose(R @ np.transpose(R, (0, 2, 1)), np.eye(3))
    assert np.allclose(np.linalg.det(R), 1.0)
    assert np.allclose(quat_to_rotmat(-q), R)            # q and -q are the same rotation
    assert np.allclose(quat_to_rotmat(np.array([[1.0, 0, 0, 0]])), np.eye(3))
    half = np.array([[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]])  # 90 deg about z
    assert np.allclose(quat_to_rotmat(half)[0] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R, quat_rot(torch.tensor(q)).numpy())


def test_sigmoid_pair():
    x = np.linspace(-8, 8, 33)
    assert np.allclose(inverse_sigmoid(sigmoid(x)), x)
    assert np.isfinite(inverse_sigmoid([0.0, 1.0])).all()


def test_random_init_and_activations():
    rng = np.random.default_rng(3)
    g = random_init(400, [-1, -2, -3], [1, 2, 3], rng, opacity=0.1)
    assert len(g) == 400 and g.sh.shape == (400, 16, 3)
    assert (g.means >= [-1, -2, -3]).all() and (g.means <= [1, 2, 3]).all()
    assert np.allclose(g.opacities, 0.1)
    assert np.allclose(g.rotations, np.eye(3))
    assert np.allclose(g.scales[:, 0], g.scales[:, 2])
    assert (g.sh[:, 1:] == 0).all()
    colors = g.sh[:, 0] * sh.C0 + 0.5
    assert colors.min() >= 0 and colors.max() <= 1


def test_knn():
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [3.0, 2.0, 0]])
    d = knn_mean_sq_dist(pts, k=1, chunk=3)
    assert np.allclose(d, [1, 1, 4, 4])
    assert np.allclose(knn_mean_sq_dist(np.zeros((1, 3))), 1.0)


def test_save_load_subset_copy(tmp_path):
    g = random_init(20, [-1] * 3, [1] * 3, np.random.default_rng(0))
    g.save(tmp_path / "g.npz")
    h = Gaussians.load(tmp_path / "g.npz")
    for k, v in g.params().items():
        assert np.array_equal(v, h.params()[k])
    s = g.subset(np.arange(20) < 5)
    assert len(s) == 5
    c = g.copy()
    c.means[0] += 1
    assert not np.allclose(c.means[0], g.means[0])


def test_sh_basis_is_orthonormal():
    d = fibonacci_sphere(20000)
    B = sh.basis(d, 3)
    gram = 4 * np.pi * B.T @ B / len(d)
    assert np.allclose(gram, np.eye(16), atol=2e-3)


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_sh_basis_matches_reference_and_grad(degree):
    rng = np.random.default_rng(degree)
    d = rng.normal(size=(30, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    B, D = sh.basis_and_grad(d, degree)
    assert B.shape == (30, sh.num_coeffs(degree))
    assert np.allclose(B, sh_basis(torch.tensor(d), degree).numpy())
    eps = 1e-6
    for j in range(3):
        dp = d.copy()
        dp[:, j] += eps
        dm = d.copy()
        dm[:, j] -= eps
        fd = (sh.basis(dp, degree) - sh.basis(dm, degree)) / (2 * eps)
        assert np.allclose(D[:, :, j], fd, atol=1e-7)


def test_sh_bad_degree():
    with pytest.raises(ValueError):
        sh.basis(np.zeros((1, 3)), 4)


def test_dc_round_trip_and_clamp():
    rgb = np.array([[0.2, 0.5, 0.9]])
    coeffs = np.zeros((1, 16, 3))
    coeffs[0, 0] = sh.rgb_to_sh(rgb)
    color, _ = sh.sh_to_color(coeffs, np.zeros((1, 3)), np.array([0, 0, 3.0]), 3)
    assert np.allclose(color, rgb)
    coeffs[0, 0] = -10
    color, cache = sh.sh_to_color(coeffs, np.zeros((1, 3)), np.array([0, 0, 3.0]), 0)
    assert np.all(color == 0) and cache["clamped"].all()


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_sh_backward_matches_autograd(degree):
    rng = np.random.default_rng(10 + degree)
    n = 25
    coeffs = rng.normal(0, 0.5, (n, 16, 3))
    means = rng.normal(size=(n, 3))
    campos = np.array([3.0, -1.0, 2.0])
    up = rng.normal(size=(n, 3))
    color, cache = sh.sh_to_color(coeffs, means, campos, degree)
    dsh, dmeans = sh.sh_backward(up, coeffs, cache)

    tc = torch.tensor(coeffs, requires_grad=True)
    tm = torch.tensor(means, requires_grad=True)
    v = tm - torch.tensor(campos)
    dirs = v / v.norm(dim=1, keepdim=True)
    B = sh_basis(dirs, degree)
    col = torch.clamp(torch.einsum("nk,nkc->nc", B, tc[:, :B.shape[1]]) + 0.5, min=0)
    assert np.allclose(color, col.detach().numpy())
    (col * torch.tensor(up)).sum().backward()
    assert np.allclose(dsh, tc.grad.numpy(), atol=1e-12)
    ref = tm.grad.numpy() if tm.grad is not None else np.zeros_like(means)
    assert np.allclose(dmeans, ref, atol=1e-12)
