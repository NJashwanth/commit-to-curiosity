"""Tile-based rasterizer: 16x16 tile binning, per-tile depth sort and
front-to-back alpha compositing, following the 3DGS CUDA rasterizer.

For one pixel, Gaussians are visited nearest first:
    alpha_i = min(0.99, o_i * exp(-0.5 d^T Q_i d))   (skipped if < 1/255)
    C      += c_i * alpha_i * T_i,   T_{i+1} = T_i (1 - alpha_i)
and the pixel stops before the Gaussian that would push T below 1e-4.
Here a whole tile is done at once: a (pixels x Gaussians) alpha matrix and a
cumulative product over its columns.
"""

from __future__ import annotations

import numpy as np


TILE = 16


def tile_grid(width: int, height: int) -> tuple[int, int]:
    return (width + TILE - 1) // TILE, (height + TILE - 1) // TILE


def tile_rects(mean2d: np.ndarray, radius: np.ndarray, width: int, height: int):
    """Inclusive-exclusive tile rectangles [x0, x1) x [y0, y1) touched by each Gaussian."""
    gx, gy = tile_grid(width, height)
    r = radius.astype(np.float64)
    x0 = np.clip(np.floor((mean2d[:, 0] - r) / TILE), 0, gx).astype(np.int64)
    y0 = np.clip(np.floor((mean2d[:, 1] - r) / TILE), 0, gy).astype(np.int64)
    x1 = np.clip(np.floor((mean2d[:, 0] + r + TILE - 1) / TILE), 0, gx).astype(np.int64)
    y1 = np.clip(np.floor((mean2d[:, 1] + r + TILE - 1) / TILE), 0, gy).astype(np.int64)
    return x0, y0, x1, y1


def bin_gaussians(mean2d, radius, depth, visible, width, height):
    """List, for every tile, the Gaussians touching it sorted front to back.

    Returns (order, starts): Gaussians for tile k are order[starts[k]:starts[k+1]].
    """
    gx, gy = tile_grid(width, height)
    x0, y0, x1, y1 = tile_rects(mean2d, radius, width, height)
    nx = np.where(visible, x1 - x0, 0)
    ny = np.where(visible, y1 - y0, 0)
    counts = np.maximum(nx, 0) * np.maximum(ny, 0)
    total = int(counts.sum())
    gid = np.repeat(np.arange(len(counts)), counts)
    if total == 0:
        return gid, np.zeros(gx * gy + 1, dtype=np.int64)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    local = np.arange(total) - first
    w = np.maximum(nx, 1)[gid]
    tx = x0[gid] + local % w
    ty = y0[gid] + local // w
    tile = ty * gx + tx
    order = np.lexsort((depth[gid], tile))  # by tile, then depth
    tile_sorted = tile[order]
    starts = np.searchsorted(tile_sorted, np.arange(gx * gy + 1))
    return gid[order], starts


def tile_pixels(k: int, width: int, height: int) -> np.ndarray:
    """Pixel-center coordinates (P, 2) and flat indices of tile k."""
    gx, _ = tile_grid(width, height)
    ty, tx = divmod(k, gx)
    xs = np.arange(tx * TILE, min((tx + 1) * TILE, width))
    ys = np.arange(ty * TILE, min((ty + 1) * TILE, height))
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel() + 0.5, Y.ravel() + 0.5], axis=1), (Y * width + X).ravel()
