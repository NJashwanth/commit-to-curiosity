"""Deterministic test images, so demos and tests need no downloads."""

from __future__ import annotations

import numpy as np


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cell: int) -> np.ndarray:
    """Value noise: random values on a coarse grid, bilinearly interpolated."""
    gh, gw = h // cell + 2, w // cell + 2
    grid = rng.random((gh, gw))
    y = np.arange(h) / cell
    x = np.arange(w) / cell
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    a = grid[y0][:, x0]
    b = grid[y0][:, x0 + 1]
    c = grid[y0 + 1][:, x0]
    d = grid[y0 + 1][:, x0 + 1]
    return a * (1 - fy) * (1 - fx) + b * (1 - fy) * fx + c * fy * (1 - fx) + d * fy * fx


def scene(height: int = 512, width: int = 512, seed: int = 7) -> np.ndarray:
    """A landscape with smooth gradients, hard edges, fine texture and saturated color.

    Each part stresses JPEG differently: the sky shows banding, the sun's rim and the
    signboard show ringing, grass shows how texture is lost at low quality, and the
    red and blue patches show chroma subsampling.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    u, v = xx / width, yy / height
    img = np.zeros((height, width, 3))
    # sky: vertical gradient from deep blue to pale orange near the horizon
    t = np.clip(v / 0.6, 0, 1)[..., None]
    img[:] = (1 - t) * np.array([40, 90, 190]) + t * np.array([250, 200, 150])
    # sun with a soft glow
    d = np.hypot(xx - 0.72 * width, yy - 0.28 * height) / height
    glow = np.clip(1 - d / 0.25, 0, 1)[..., None] ** 2
    img = img * (1 - 0.5 * glow) + 0.5 * glow * np.array([255, 230, 160])
    img[d < 0.07] = [255, 240, 200]
    # two mountain ridges
    for base, amp, freq, color, shade in (
        (0.55, 0.08, 9.0, np.array([90, 100, 130]), 0.25),
        (0.66, 0.05, 17.0, np.array([60, 80, 70]), 0.35),
    ):
        ridge = base - amp * (np.sin(u * freq) * 0.6 + np.sin(u * freq * 2.3 + 1.0) * 0.4)
        mask = v > ridge
        noise = _smooth_noise(rng, height, width, max(4, width // 40))
        img[mask] = color * (1 - shade + shade * noise[mask])[:, None]
    # grass: high-frequency texture in the foreground
    grass = v > 0.78
    tex = 0.6 * rng.random((height, width)) + 0.4 * _smooth_noise(rng, height, width, 6)
    img[grass] = np.array([60, 140, 50]) * (0.6 + 0.6 * tex[grass])[:, None]
    # a signboard with sharp saturated color blocks and thin dark stripes
    y0, y1 = int(0.62 * height), int(0.9 * height)
    x0, x1 = int(0.08 * width), int(0.42 * width)
    img[y0:y1, x0:x1] = [245, 245, 235]
    img[y0 + 4 : y0 + (y1 - y0) // 2, x0 + 4 : x0 + (x1 - x0) // 2] = [220, 30, 40]
    img[y0 + 4 : y0 + (y1 - y0) // 2, x0 + (x1 - x0) // 2 + 2 : x1 - 4] = [30, 60, 210]
    for k in range(y0 + (y1 - y0) // 2 + 6, y1 - 4, 6):
        img[k : k + 2, x0 + 6 : x1 - 6] = [20, 20, 20]
    return np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).round().astype(np.uint8)


def gradient(height: int = 64, width: int = 64) -> np.ndarray:
    """A smooth diagonal RGB gradient (easy for JPEG)."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = 255 * xx / max(width - 1, 1)
    g = 255 * yy / max(height - 1, 1)
    b = 255 * (xx + yy) / max(width + height - 2, 1)
    return np.stack([r, g, b], axis=-1).round().astype(np.uint8)


def checker(height: int = 64, width: int = 64, cell: int = 4) -> np.ndarray:
    """Black and white squares: the worst case for ringing."""
    yy, xx = np.mgrid[0:height, 0:width]
    on = ((yy // cell + xx // cell) % 2).astype(np.uint8) * 255
    return np.stack([on] * 3, axis=-1)


def noise(height: int = 64, width: int = 64, seed: int = 0) -> np.ndarray:
    """Uniform random RGB noise: the worst case for compression."""
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


IMAGES = {"scene": scene, "gradient": gradient, "checker": checker, "noise": noise}
