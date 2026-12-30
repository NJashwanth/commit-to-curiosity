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

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .gaussians import Gaussians
from .project import Projection, project_gaussians
from .sh import sh_to_color

TILE = 16
ALPHA_MAX = 0.99
ALPHA_MIN = 1.0 / 255.0
T_MIN = 1e-4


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


def composite_tile(pix, mean2d, conic, opacity, colors):
    """Front-to-back compositing of K depth-sorted Gaussians over P pixels.

    Returns a dict with the color (P, 3), final transmittance (P,) and the
    intermediates the backward pass needs.
    """
    dx = pix[:, 0:1] - mean2d[None, :, 0]                # (P, K)
    dy = pix[:, 1:2] - mean2d[None, :, 1]
    qa, qb, qc = conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]
    power = -0.5 * (qa * dx * dx + qc * dy * dy) - qb * dx * dy
    G = np.exp(np.minimum(power, 0.0))
    raw = opacity[None, :] * G
    alpha = np.minimum(raw, ALPHA_MAX)
    keep = alpha >= ALPHA_MIN
    alpha = np.where(keep, alpha, 0.0)
    T_after = np.cumprod(1.0 - alpha, axis=1)
    valid = keep & (T_after >= T_MIN)
    a = np.where(valid, alpha, 0.0)
    one_minus = 1.0 - a
    T = np.cumprod(np.concatenate([np.ones((a.shape[0], 1), a.dtype), one_minus[:, :-1]], axis=1), axis=1)
    w = a * T
    color = w @ colors
    T_final = T[:, -1] * one_minus[:, -1]
    return {"color": color, "T_final": T_final, "dx": dx, "dy": dy, "G": G, "raw": raw,
            "a": a, "T": T, "w": w, "valid": valid}


@dataclass
class RenderResult:
    image: np.ndarray        # (H, W, 3)
    alpha: np.ndarray        # (H, W) accumulated opacity
    proj: Projection
    colors: np.ndarray       # (N, 3)
    color_cache: dict
    order: np.ndarray
    starts: np.ndarray
    background: np.ndarray
    sh_degree: int
    tiles: dict | None = None  # per-tile intermediates kept for the backward pass
    dtype: type = np.float64


def render(g: Gaussians, cam: Camera, background=(1.0, 1.0, 1.0), sh_degree: int = 3,
           keep: bool = False, dtype=np.float64) -> RenderResult:
    """Render an (H, W, 3) image.

    keep=True stores each tile's compositing intermediates so the backward
    pass does not have to replay the forward. dtype=np.float32 composites in
    single precision (faster, used for training; tests use float64).
    """
    W, H = cam.width, cam.height
    bg = np.asarray(background, dtype=np.float64)
    proj = project_gaussians(g, cam)
    colors, ccache = sh_to_color(g.sh, g.means, cam.center, sh_degree)
    opacity = g.opacities
    order, starts = bin_gaussians(proj.mean2d, proj.radius, proj.depth, proj.visible, W, H)
    img = np.tile(bg, (H * W, 1))
    acc = np.zeros(H * W)
    tiles = {} if keep else None
    m2, cn = proj.mean2d.astype(dtype), proj.conic.astype(dtype)
    op, col = opacity.astype(dtype), colors.astype(dtype)
    for k in range(len(starts) - 1):
        s, e = starts[k], starts[k + 1]
        if s == e:
            continue
        idx = order[s:e]
        pix, flat = tile_pixels(k, W, H)
        out = composite_tile(pix.astype(dtype), m2[idx], cn[idx], op[idx], col[idx])
        img[flat] = out["color"] + out["T_final"][:, None] * bg
        acc[flat] = 1.0 - out["T_final"]
        if keep:
            out.pop("color")
            tiles[k] = out
    return RenderResult(img.reshape(H, W, 3), acc.reshape(H, W), proj, colors, ccache,
                        order, starts, bg, sh_degree, tiles, dtype)
