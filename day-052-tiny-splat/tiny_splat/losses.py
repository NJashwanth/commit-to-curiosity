"""Photometric loss: (1 - lambda) L1 + lambda (1 - SSIM), lambda = 0.2, with
an analytic gradient. SSIM uses an 11x11 Gaussian window (sigma 1.5) and
zero padding, as in the 3DGS reference."""

from __future__ import annotations

import numpy as np

C1 = 0.01 ** 2
C2 = 0.03 ** 2


def gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - size // 2
    w = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return w / w.sum()


def blur(img: np.ndarray, win: np.ndarray | None = None) -> np.ndarray:
    """Separable 'same' filtering of an (H, W, C) image with zero padding.

    The window is symmetric, so this operator is its own adjoint.
    """
    win = gaussian_window() if win is None else win
    r = len(win) // 2
    H, W = img.shape[:2]
    p = np.pad(img, ((r, r), (0, 0), (0, 0)))
    out = sum(win[k] * p[k:k + H] for k in range(len(win)))
    p = np.pad(out, ((0, 0), (r, r), (0, 0)))
    return sum(win[k] * p[:, k:k + W] for k in range(len(win)))


def ssim(x: np.ndarray, y: np.ndarray) -> float:
    return ssim_and_grad(x, y)[0]


def ssim_and_grad(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean SSIM of x against y and its gradient with respect to x."""
    mx, my = blur(x), blur(y)
    exx, eyy, exy = blur(x * x), blur(y * y), blur(x * y)
    sxx, syy, sxy = exx - mx * mx, eyy - my * my, exy - mx * my
    A1 = 2 * mx * my + C1
    A2 = 2 * sxy + C2
    B1 = mx * mx + my * my + C1
    B2 = sxx + syy + C2
    S = (A1 * A2) / (B1 * B2)
    n = S.size
    g_mx = ((2 * my * A2 - 2 * my * A1) / (B1 * B2) - S * (2 * mx / B1 - 2 * mx / B2)) / n
    g_exx = (-S / B2) / n
    g_exy = (2 * A1 / (B1 * B2)) / n
    grad = blur(g_mx) + 2 * x * blur(g_exx) + y * blur(g_exy)
    return float(S.mean()), grad


def l1_and_grad(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    diff = x - y
    return float(np.abs(diff).mean()), np.sign(diff) / diff.size


def loss_and_grad(x: np.ndarray, y: np.ndarray, lam: float = 0.2) -> tuple[float, np.ndarray]:
    l1, g1 = l1_and_grad(x, y)
    s, gs = ssim_and_grad(x, y)
    return (1 - lam) * l1 + lam * (1 - s), (1 - lam) * g1 - lam * gs


def psnr(x: np.ndarray, y: np.ndarray) -> float:
    mse = float(np.mean((np.clip(x, 0, 1) - y) ** 2))
    return float("inf") if mse == 0 else -10.0 * np.log10(mse)
