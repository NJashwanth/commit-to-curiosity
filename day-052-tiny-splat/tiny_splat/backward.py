"""Hand-derived gradients of the whole forward pipeline.

Compositing is replayed back to front: for the Gaussians covering a pixel,
    dL/dc_i     = dL/dC * alpha_i T_i
    dL/dalpha_i = dL/dC . (c_i T_i - S_i / (1 - alpha_i)),
where S_i is everything composited behind i (later Gaussians and the
background). S_i is a reverse cumulative sum, so each tile is replayed with
one suffix sum instead of a loop. The gradient then flows to opacity, the
2D mean and conic, through the conic inverse, the EWA projection
Sigma' = J W Sigma W^T J^T, Sigma = (R S)(R S)^T, the quaternion and the
log-scales, and through the SH color's dependence on the view direction.
"""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .gaussians import Gaussians
from .raster import RenderResult, composite_tile, tile_pixels
from .sh import sh_backward


def composite_backward(dC, pix, mean2d, conic, opacity, colors, bg, out=None):
    """Gradients for one tile. dC: (P, 3). Returns per-Gaussian grads.

    out holds the forward intermediates; when missing, the tile is replayed.
    """
    if out is None:
        out = composite_tile(pix, mean2d, conic, opacity, colors)
    w, T, a, G, raw = out["w"], out["T"], out["a"], out["G"], out["raw"]
    dcolors = w.T @ dC                                   # (K, 3)
    g = dC @ colors.T                                    # (P, K): dC . c_k
    contrib = w * g
    behind = np.cumsum(contrib[:, ::-1], axis=1)[:, ::-1] - contrib
    behind += (out["T_final"] * (dC @ bg))[:, None]
    dalpha = np.where(out["valid"], g * T - behind / (1.0 - a), 0.0)
    draw = np.where(raw < 0.99, dalpha, 0.0)            # min(0.99, .) clamp
    dopacity = np.sum(draw * G, axis=0)
    dpower = draw * opacity[None, :] * G                # (P, K)
    dx, dy = out["dx"], out["dy"]
    qa, qb, qc = conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]
    # power = -0.5 d^T Q d with d = pix - mean  =>  dpower/dmean = Q d
    dmean = np.stack([np.sum(dpower * (qa * dx + qb * dy), axis=0),
                      np.sum(dpower * (qb * dx + qc * dy), axis=0)], axis=1)
    dQ = np.empty((len(opacity), 2, 2), dtype=dpower.dtype)
    dQ[:, 0, 0] = -0.5 * np.sum(dpower * dx * dx, axis=0)
    dQ[:, 0, 1] = -0.5 * np.sum(dpower * dx * dy, axis=0)
    dQ[:, 1, 0] = dQ[:, 0, 1]
    dQ[:, 1, 1] = -0.5 * np.sum(dpower * dy * dy, axis=0)
    return dmean, dQ, dopacity, dcolors


def rotmat_backward(dR: np.ndarray, quats: np.ndarray) -> np.ndarray:
    """dL/dq for the unnormalized quaternion given dL/dR."""
    n = np.linalg.norm(quats, axis=1, keepdims=True)
    q = quats / n
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    G = dR
    dw = 2 * (-z * G[:, 0, 1] + y * G[:, 0, 2] + z * G[:, 1, 0] - x * G[:, 1, 2]
              - y * G[:, 2, 0] + x * G[:, 2, 1])
    dx = 2 * (y * G[:, 0, 1] + z * G[:, 0, 2] + y * G[:, 1, 0] - 2 * x * G[:, 1, 1]
              - w * G[:, 1, 2] + z * G[:, 2, 0] + w * G[:, 2, 1] - 2 * x * G[:, 2, 2])
    dy = 2 * (-2 * y * G[:, 0, 0] + x * G[:, 0, 1] + w * G[:, 0, 2] + x * G[:, 1, 0]
              + z * G[:, 1, 2] - w * G[:, 2, 0] + z * G[:, 2, 1] - 2 * y * G[:, 2, 2])
    dz = 2 * (-2 * z * G[:, 0, 0] - w * G[:, 0, 1] + x * G[:, 0, 2] + w * G[:, 1, 0]
              - 2 * z * G[:, 1, 1] + y * G[:, 1, 2] + x * G[:, 2, 0] + y * G[:, 2, 1])
    dqn = np.stack([dw, dx, dy, dz], axis=1)
    return (dqn - q * np.sum(dqn * q, axis=1, keepdims=True)) / n


def projection_backward(dmean2d, dconic, g: Gaussians, cam: Camera, r: RenderResult):
    """Chain dL/dmean2d and dL/dconic back to means, log-scales and quaternions."""
    p = r.proj
    vis = p.visible
    Q = p.conic
    # conic = cov2d^-1  =>  dL/dcov2d = -Q dQ Q
    dcov2d = -Q @ dconic @ Q
    dcov2d[~vis] = 0.0
    J, M = p.J, p.M
    Jt = np.transpose(J, (0, 2, 1))
    dM = Jt @ dcov2d @ J
    dJ = 2.0 * dcov2d @ J @ M
    W = cam.R
    dSigma = W.T @ dM @ W
    L = p.R * p.scales[:, None, :]
    dL = 2.0 * dSigma @ L
    dR = dL * p.scales[:, None, :]
    dscales = np.sum(dL * p.R, axis=1)
    dlog_scales = dscales * p.scales
    dquats = rotmat_backward(dR, g.quats)

    # camera-space center: mean2d and J both depend on t
    t = p.t
    z = np.where(vis, t[:, 2], 1.0)
    fx, fy = cam.fx, cam.fy
    dt = np.zeros_like(t)
    dt[:, 0] = dmean2d[:, 0] * fx / z
    dt[:, 1] = dmean2d[:, 1] * fy / z
    dt[:, 2] = -(dmean2d[:, 0] * fx * t[:, 0] + dmean2d[:, 1] * fy * t[:, 1]) / (z * z)
    mx = p.in_fov[:, 0].astype(np.float64)
    my = p.in_fov[:, 1].astype(np.float64)
    rx, ry = p.ratio[:, 0], p.ratio[:, 1]
    dt[:, 0] += dJ[:, 0, 2] * (-fx / (z * z)) * mx
    dt[:, 1] += dJ[:, 1, 2] * (-fy / (z * z)) * my
    dt[:, 2] += (dJ[:, 0, 0] * (-fx / (z * z)) + dJ[:, 1, 1] * (-fy / (z * z))
                 + dJ[:, 0, 2] * fx * rx / (z * z) * (1 + mx)
                 + dJ[:, 1, 2] * fy * ry / (z * z) * (1 + my))
    dt[~vis] = 0.0
    dmeans = dt @ W
    dlog_scales[~vis] = 0.0
    dquats[~vis] = 0.0
    return dmeans, dlog_scales, dquats


def render_backward(dimage: np.ndarray, g: Gaussians, cam: Camera, r: RenderResult) -> dict:
    """Gradients of the loss for every parameter, given dL/dimage (H, W, 3).

    Also returns "mean2d", the screen-space positional gradient that adaptive
    densification accumulates.
    """
    Wd, H = cam.width, cam.height
    n = len(g)
    p = r.proj
    opacity = g.opacities
    dt = r.dtype
    dflat = dimage.reshape(H * Wd, 3).astype(dt)
    m2, cn = p.mean2d.astype(dt), p.conic.astype(dt)
    op, col, bg = opacity.astype(dt), r.colors.astype(dt), r.background.astype(dt)
    dmean2d = np.zeros((n, 2))
    dconic = np.zeros((n, 2, 2))
    dopacity = np.zeros(n)
    dcolors = np.zeros((n, 3))
    for k in range(len(r.starts) - 1):
        s, e = r.starts[k], r.starts[k + 1]
        if s == e:
            continue
        idx = r.order[s:e]
        pix, flat = tile_pixels(k, Wd, H)
        cached = r.tiles.get(k) if r.tiles is not None else None
        dm, dq, do, dc = composite_backward(dflat[flat], pix.astype(dt), m2[idx], cn[idx],
                                            op[idx], col[idx], bg, cached)
        dmean2d[idx] += dm  # a Gaussian appears at most once per tile
        dconic[idx] += dq
        dopacity[idx] += do
        dcolors[idx] += dc
    dsh, dmeans_color = sh_backward(dcolors, g.sh, r.color_cache)
    dmeans, dlog_scales, dquats = projection_backward(dmean2d, dconic, g, cam, r)
    return {
        "means": dmeans + dmeans_color,
        "log_scales": dlog_scales,
        "quats": dquats,
        "opacity_logits": dopacity * opacity * (1.0 - opacity),
        "sh": dsh,
        "mean2d": dmean2d,
    }
