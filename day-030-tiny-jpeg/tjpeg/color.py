"""Color conversion and chroma resampling, using libjpeg-turbo's exact integer arithmetic.

Everything here works on int64 NumPy arrays. The fixed-point constants and rounding
biases are the ones in jccolor.c, jdcolor.c, jcsample.c and jdsample.c, so results
match libjpeg-turbo sample for sample rather than approximately.
"""

from __future__ import annotations

import numpy as np

SCALEBITS = 16
ONE_HALF = 1 << (SCALEBITS - 1)
CBCR_OFFSET = 128 << SCALEBITS


def fix(x: float) -> int:
    return int(x * (1 << SCALEBITS) + 0.5)


def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """JFIF RGB to YCbCr (jccolor.c rgb_ycc_convert). Input HxWx3 uint8, output 3 int64 planes."""
    r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
    y = (fix(0.29900) * r + fix(0.58700) * g + fix(0.11400) * b + ONE_HALF) >> SCALEBITS
    # libjpeg uses a rounding fudge of 0.5 - epsilon for Cb and Cr so 255 never overflows.
    cb = ((-fix(0.16874)) * r + (-fix(0.33126)) * g + fix(0.50000) * b + CBCR_OFFSET + ONE_HALF - 1) >> SCALEBITS
    cr = (fix(0.50000) * r + (-fix(0.41869)) * g + (-fix(0.08131)) * b + CBCR_OFFSET + ONE_HALF - 1) >> SCALEBITS
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """JFIF YCbCr to RGB (jdcolor.c ycc_rgb_convert). Returns HxWx3 uint8."""
    xb = cb.astype(np.int64) - 128
    xr = cr.astype(np.int64) - 128
    y = y.astype(np.int64)
    r = y + ((fix(1.40200) * xr + ONE_HALF) >> SCALEBITS)
    g = y + (((-fix(0.34414)) * xb + ONE_HALF + (-fix(0.71414)) * xr) >> SCALEBITS)
    b = y + ((fix(1.77200) * xb + ONE_HALF) >> SCALEBITS)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def pad_edges(plane: np.ndarray, height: int, width: int) -> np.ndarray:
    """Grow a plane to height x width by repeating its last row and column."""
    h, w = plane.shape
    if h == height and w == width:
        return plane
    if h > height or w > width:
        plane = plane[:height, :width]
        h, w = plane.shape
    return np.pad(plane, ((0, height - h), (0, width - w)), mode="edge")


def downsample(plane: np.ndarray, hf: int, vf: int) -> np.ndarray:
    """Shrink a plane by hf x vf, rounding like jcsample.c.

    2x1 and 2x2 use libjpeg's alternating ordered-dither bias (0,1 and 1,2) so rounding
    errors don't drift in one direction; other integral factors use a rounded box average.
    The plane's size must already be a multiple of the factors.
    """
    p = plane.astype(np.int64)
    h, w = p.shape
    if hf == 1 and vf == 1:
        return p
    if hf == 2 and vf == 1:
        bias = np.arange(w // 2) & 1
        return (p[:, 0::2] + p[:, 1::2] + bias) >> 1
    if hf == 2 and vf == 2:
        bias = 1 + (np.arange(w // 2) & 1)
        return (p[0::2, 0::2] + p[0::2, 1::2] + p[1::2, 0::2] + p[1::2, 1::2] + bias) >> 2
    n = hf * vf
    sums = p.reshape(h // vf, vf, w // hf, hf).sum(axis=(1, 3))
    return (sums + n // 2) // n


def _above(c: np.ndarray) -> np.ndarray:
    return np.concatenate([c[:1], c[:-1]], axis=0)


def _below(c: np.ndarray) -> np.ndarray:
    return np.concatenate([c[1:], c[-1:]], axis=0)


def _left(c: np.ndarray) -> np.ndarray:
    return np.concatenate([c[:, :1], c[:, :-1]], axis=1)


def _right(c: np.ndarray) -> np.ndarray:
    return np.concatenate([c[:, 1:], c[:, -1:]], axis=1)


def _interleave_cols(even: np.ndarray, odd: np.ndarray) -> np.ndarray:
    out = np.empty((even.shape[0], even.shape[1] * 2), dtype=np.int64)
    out[:, 0::2] = even
    out[:, 1::2] = odd
    return out


def _interleave_rows(even: np.ndarray, odd: np.ndarray) -> np.ndarray:
    out = np.empty((even.shape[0] * 2, even.shape[1]), dtype=np.int64)
    out[0::2] = even
    out[1::2] = odd
    return out


def upsample(plane: np.ndarray, hf: int, vf: int, fancy: bool = True) -> np.ndarray:
    """Grow a plane by hf x vf like jdsample.c.

    With `fancy`, 2x1, 1x2 and 2x2 use libjpeg's "fancy" triangle filter (each output
    sample is 3/4 of its nearest input plus 1/4 of the next nearest, with libjpeg's
    exact rounding biases) and edges repeat the last real sample. Other factors, or
    planes too narrow for the filter, repeat samples (box upsampling).
    """
    c = plane.astype(np.int64)
    if hf == 1 and vf == 1:
        return c
    w = c.shape[1]
    if fancy and hf == 2 and vf == 1 and w > 2:
        t = 3 * c
        return _interleave_cols((t + _left(c) + 1) >> 2, (t + _right(c) + 2) >> 2)
    if fancy and hf == 1 and vf == 2:
        t = 3 * c
        return _interleave_rows((t + _above(c) + 1) >> 2, (t + _below(c) + 2) >> 2)
    if fancy and hf == 2 and vf == 2 and w > 2:
        rows = []
        for colsum in (3 * c + _above(c), 3 * c + _below(c)):
            t = 3 * colsum
            rows.append(_interleave_cols((t + _left(colsum) + 8) >> 4, (t + _right(colsum) + 7) >> 4))
        return _interleave_rows(rows[0], rows[1])
    return np.repeat(np.repeat(c, vf, axis=0), hf, axis=1)
