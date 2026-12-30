import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tiny_splat.adam import Adam, exp_lr
from tiny_splat.losses import (blur, gaussian_window, l1_and_grad, loss_and_grad, psnr,
                               ssim, ssim_and_grad)


def torch_ssim(x, y):
    """The 3DGS reference SSIM: 11x11 Gaussian window, sigma 1.5, zero padding."""
    w1 = torch.tensor(gaussian_window(), dtype=x.dtype)
    win = (w1[:, None] @ w1[None, :])[None, None].repeat(3, 1, 1, 1)
    X = x.permute(2, 0, 1)[None]
    Y = y.permute(2, 0, 1)[None]
    conv = lambda a: F.conv2d(a, win, padding=5, groups=3)
    mx, my = conv(X), conv(Y)
    sxx = conv(X * X) - mx ** 2
    syy = conv(Y * Y) - my ** 2
    sxy = conv(X * Y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean()


def test_window():
    w = gaussian_window()
    assert len(w) == 11 and np.isclose(w.sum(), 1) and np.argmax(w) == 5


def test_blur_is_self_adjoint():
    rng = np.random.default_rng(0)
    a, b = rng.random((20, 17, 3)), rng.random((20, 17, 3))
    assert np.isclose(np.sum(blur(a) * b), np.sum(a * blur(b)))


def test_ssim_value_and_gradient_match_torch():
    rng = np.random.default_rng(1)
    y = rng.random((24, 30, 3))
    x = np.clip(y + rng.normal(0, 0.1, y.shape), 0, 1)
    tx = torch.tensor(x, requires_grad=True)
    ref = torch_ssim(tx, torch.tensor(y))
    ref.backward()
    val, grad = ssim_and_grad(x, y)
    assert np.isclose(val, ref.item(), atol=1e-12)
    assert np.allclose(grad, tx.grad.numpy(), atol=1e-12)
    assert np.isclose(ssim(y, y), 1.0)


def test_l1_and_combined_loss():
    rng = np.random.default_rng(2)
    x, y = rng.random((8, 9, 3)), rng.random((8, 9, 3))
    v, g = l1_and_grad(x, y)
    tx = torch.tensor(x, requires_grad=True)
    ty = torch.tensor(y)
    (tx - ty).abs().mean().backward()
    assert np.isclose(v, np.abs(x - y).mean()) and np.allclose(g, tx.grad.numpy())
    loss, grad = loss_and_grad(x, y, 0.2)
    tx = torch.tensor(x, requires_grad=True)
    tl = 0.8 * (tx - ty).abs().mean() + 0.2 * (1 - torch_ssim(tx, ty))
    tl.backward()
    assert np.isclose(loss, tl.item()) and np.allclose(grad, tx.grad.numpy())


def test_psnr():
    a = np.zeros((4, 4, 3))
    assert psnr(a, a) == float("inf")
    assert np.isclose(psnr(a + 0.1, a), 20.0)


def test_adam_matches_torch():
    rng = np.random.default_rng(3)
    p0 = {"a": rng.normal(size=(5, 3)), "b": rng.normal(size=(4,))}
    lrs = {"a": 0.01, "b": 0.05}
    opt = Adam({k: v.copy() for k, v in p0.items()}, lrs)
    tp = {k: torch.tensor(v, requires_grad=True) for k, v in p0.items()}
    topt = torch.optim.Adam([{"params": [tp["a"]], "lr": 0.01}, {"params": [tp["b"]], "lr": 0.05}],
                            eps=1e-15)
    params = {k: v.copy() for k, v in p0.items()}
    for step in range(20):
        grads = {k: rng.normal(size=v.shape) for k, v in p0.items()}
        params = opt.step(params, grads)
        topt.zero_grad()
        for k in tp:
            tp[k].grad = torch.tensor(grads[k])
        topt.step()
    for k in params:
        assert np.allclose(params[k], tp[k].detach().numpy(), atol=1e-12)


def test_adam_per_element_lr_and_bookkeeping():
    opt = Adam({"x": np.zeros((3, 2))}, {"x": np.array([[1.0, 0.0]])})
    out = opt.step({"x": np.zeros((3, 2))}, {"x": np.ones((3, 2))})
    assert np.allclose(out["x"][:, 0], -1.0) and np.allclose(out["x"][:, 1], 0.0)
    opt.append(2)
    assert opt.m["x"].shape == (5, 2) and np.all(opt.m["x"][3:] == 0)
    opt.keep(np.array([True, False, True, True, False]))
    assert opt.v["x"].shape == (3, 2)
    opt.reset("x", np.array([True, False, False]))
    assert np.all(opt.m["x"][0] == 0) and np.all(opt.m["x"][1] != 0)
    opt.reset("x")
    assert np.all(opt.v["x"] == 0)


@pytest.mark.parametrize("step,expect", [(0, 1e-2), (100, 1e-4), (50, 1e-3), (500, 1e-4)])
def test_exp_lr(step, expect):
    assert np.isclose(exp_lr(step, 1e-2, 1e-4, 100), expect)
