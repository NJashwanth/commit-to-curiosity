"""Compositing and SH gradients against torch.autograd.

The torch side starts from the 2D quantities (mean2d, conic, opacity, color)
as leaves, so these tests isolate the compositing backward."""

import numpy as np
import pytest
import torch

from conftest import make_camera, make_scene
from tiny_splat.backward import composite_backward
from tiny_splat.raster import TILE, composite_tile, render, tile_pixels


def torch_composite(pix, mean2d, conic, opacity, colors, bg):
    px, py = torch.tensor(pix[:, 0]), torch.tensor(pix[:, 1])
    dx = px[:, None] - mean2d[None, :, 0]
    dy = py[:, None] - mean2d[None, :, 1]
    power = -0.5 * (conic[:, 0] * dx * dx + conic[:, 2] * dy * dy) - conic[:, 1] * dx * dy
    alpha = torch.clamp(opacity[None] * torch.exp(power), max=0.99)
    with torch.no_grad():
        keep = alpha >= 1 / 255
    alpha = torch.where(keep, alpha, torch.zeros_like(alpha))
    with torch.no_grad():
        valid = torch.cumprod(1 - alpha, 1) >= 1e-4
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], 1), 1)
    return (alpha * T) @ colors + (T[:, -1] * (1 - alpha[:, -1]))[:, None] * torch.tensor(bg)


def random_tile(seed, k=40):
    rng = np.random.default_rng(seed)
    pix = np.stack(np.meshgrid(np.arange(TILE) + 0.5, np.arange(TILE) + 0.5), -1).reshape(-1, 2)
    mean2d = rng.uniform(-4, 20, (k, 2))
    A = rng.normal(size=(k, 2, 2)) * 3
    cov = A @ np.transpose(A, (0, 2, 1)) + np.eye(2)
    conic = np.linalg.inv(cov)
    opacity = rng.uniform(0.05, 1.0, k)
    opacity[:3] = 0.999          # some hit the 0.99 clamp
    colors = rng.random((k, 3))
    bg = rng.random(3)
    return pix, mean2d, conic, opacity, colors, bg


def rel_err(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_composite_backward_matches_autograd(seed):
    pix, mean2d, conic, opacity, colors, bg = random_tile(seed)
    rng = np.random.default_rng(seed + 50)
    dC = rng.normal(size=(len(pix), 3))
    dm, dQ, do, dc = composite_backward(dC, pix, mean2d, conic, opacity, colors, bg)

    tm = torch.tensor(mean2d, requires_grad=True)
    tq = torch.tensor(np.stack([conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]], 1), requires_grad=True)
    to = torch.tensor(opacity, requires_grad=True)
    tc = torch.tensor(colors, requires_grad=True)
    out = torch_composite(pix, tm, tq, to, tc, bg)
    assert np.allclose(out.detach().numpy(),
                       composite_tile(pix, mean2d, conic, opacity, colors)["color"]
                       + composite_tile(pix, mean2d, conic, opacity, colors)["T_final"][:, None] * bg)
    (out * torch.tensor(dC)).sum().backward()
    assert rel_err(dm, tm.grad.numpy()) < 1e-10
    assert rel_err(do, to.grad.numpy()) < 1e-10
    assert rel_err(dc, tc.grad.numpy()) < 1e-10
    # the symmetric matrix gradient maps to (a, b, c) as (dQ00, 2 dQ01, dQ11)
    ours = np.stack([dQ[:, 0, 0], 2 * dQ[:, 0, 1], dQ[:, 1, 1]], 1)
    assert rel_err(ours, tq.grad.numpy()) < 1e-10


def test_composite_backward_with_early_termination():
    pix = np.array([[0.5, 0.5], [3.0, 1.0]])
    k = 8
    mean2d = np.zeros((k, 2)) + 0.5
    conic = np.tile(np.eye(2) * 0.1, (k, 1, 1))
    opacity = np.linspace(0.6, 0.95, k)
    colors = np.random.default_rng(0).random((k, 3))
    bg = np.array([1.0, 1.0, 1.0])
    out = composite_tile(pix, mean2d, conic, opacity, colors)
    assert not out["valid"][0].all()
    dC = np.ones((2, 3))
    dm, dQ, do, dc = composite_backward(dC, pix, mean2d, conic, opacity, colors, bg)
    tm = torch.tensor(mean2d, requires_grad=True)
    tq = torch.tensor(np.stack([conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]], 1), requires_grad=True)
    to = torch.tensor(opacity, requires_grad=True)
    tc = torch.tensor(colors, requires_grad=True)
    torch_composite(pix, tm, tq, to, tc, bg).sum().backward()
    assert rel_err(do, to.grad.numpy()) < 1e-10
    assert rel_err(dc, tc.grad.numpy()) < 1e-10
    assert np.all(do[~out["valid"].any(0)] == 0)   # terminated Gaussians get nothing


def test_cached_and_replayed_backward_agree(scene, camera):
    r = render(scene, camera, keep=True)
    k = next(iter(r.tiles))
    s, e = r.starts[k], r.starts[k + 1]
    idx = r.order[s:e]
    pix, _ = tile_pixels(k, camera.width, camera.height)
    p = r.proj
    args = (np.ones((len(pix), 3)), pix, p.mean2d[idx], p.conic[idx], scene.opacities[idx],
            r.colors[idx], r.background)
    a = composite_backward(*args)
    b = composite_backward(*args, out=r.tiles[k])
    for x, y in zip(a, b):
        assert np.allclose(x, y)
