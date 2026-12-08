"""Image quality metrics."""

from __future__ import annotations

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB for 8-bit images (inf when identical)."""
    err = mse(a, b)
    return float("inf") if err == 0 else 10 * np.log10(255.0**2 / err)


def bits_per_pixel(nbytes: int, image: np.ndarray) -> float:
    return 8.0 * nbytes / (image.shape[0] * image.shape[1])
