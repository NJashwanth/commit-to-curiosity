"""Making realistic test pictures of a symbol: rotation, perspective, blur,
noise, low contrast, uneven light and damage, all seeded and repeatable."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter

from .render import to_image


def perspective_coeffs(dst_quad, src_quad) -> list[float]:
    """PIL's PERSPECTIVE data mapping output pixel -> input pixel."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst_quad, src_quad):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def photograph(
    modules: np.ndarray,
    *,
    scale: int = 6,
    border: int = 4,
    angle: float = 0.0,
    tilt: float = 0.0,
    blur: float = 0.0,
    noise: float = 0.0,
    contrast: float = 1.0,
    gradient: float = 0.0,
    canvas: int | None = None,
    seed: int = 0,
) -> Image.Image:
    """A grey picture of the symbol as a camera might see it.

    angle: degrees of in-plane rotation. tilt: 0..0.4, how far the far edge
    shrinks (perspective). gradient: 0..1 strength of a light falloff across
    the picture. contrast: 1 is black on white, 0.3 is grey on light grey.
    """
    rng = np.random.default_rng(seed)
    img = to_image(modules, scale=scale, border=border)
    w = img.size[0]
    size = canvas or int(w * 1.6)
    big = Image.new("L", (size, size), 255)
    off = (size - w) // 2
    big.paste(img, (off, off))
    img = big
    if tilt:
        s = size
        k = tilt * s / 2
        quad = [(0 + k * rng.uniform(0.5, 1), 0), (s - k * rng.uniform(0.5, 1), 0), (s, s), (0, s)]
        # output pixel -> input pixel: the square is squeezed onto the trapezoid
        coeffs = perspective_coeffs(quad, [(0, 0), (s, 0), (s, s), (0, s)])
        img = img.transform((s, s), Image.PERSPECTIVE, coeffs, Image.BILINEAR, fillcolor=255)
    if angle:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(img, np.float32)
    lo, hi = 255 * (1 - contrast) * 0.6, 255 - 255 * (1 - contrast) * 0.4
    a = lo + (a / 255) * (hi - lo)
    if gradient:
        yy, xx = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
        theta = rng.uniform(0, 2 * math.pi)
        ramp = (xx * math.cos(theta) + yy * math.sin(theta)) / a.shape[0]
        ramp = (ramp - ramp.min()) / (np.ptp(ramp) or 1)
        a = a * (1 - gradient * ramp)
    if noise:
        a = a + rng.normal(0, noise, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")


def stain(modules: np.ndarray, fraction: float, seed: int = 0, colour: int | None = None) -> np.ndarray:
    """Paint one square blot covering about fraction of the symbol's area, away from the finders."""
    rng = np.random.default_rng(seed)
    n = modules.shape[0]
    side = max(1, int(round(math.sqrt(fraction) * n)))
    side = min(side, n - 16)
    lo, hi = 8, n - 8 - side
    r = int(rng.integers(lo, max(lo, hi) + 1))
    c = int(rng.integers(lo, max(lo, hi) + 1))
    out = modules.copy()
    out[r : r + side, c : c + side] = rng.integers(0, 2) if colour is None else colour
    return out
