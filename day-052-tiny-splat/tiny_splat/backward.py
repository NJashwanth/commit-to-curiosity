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

from .raster import composite_tile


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
