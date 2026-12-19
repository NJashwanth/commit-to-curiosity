"""FFT-accelerated interpolation for the repulsive forces (FIt-SNE).

Linderman et al. (2019) noticed that the repulsion is a sum of a smooth kernel
over all points, so it can be done the way physicists do N-body problems on a
mesh:

1. Cover the embedding with a grid of boxes and put p equally spaced
   interpolation nodes in each box along every axis, which makes one big
   uniform grid.
2. Spread each point's "charge" onto the nodes of its own box with Lagrange
   polynomial weights (p^2 nodes per point in 2-D).
3. On a uniform grid the kernel sum is a convolution, so one FFT does it for
   every node at once.
4. Interpolate the node potentials back to each point with the same weights.

Two kernels cover everything t-SNE needs: K(y, z) = 1 / (1 + |y - z|^2) with
charge 1 gives each point's row sum (so Z), and K^2 with charges 1, y_x, y_y
gives sum_j w_ij^2 and sum_j w_ij^2 y_j, so the repulsion
sum_j w_ij^2 (y_i - y_j) = y_i * sum_j w_ij^2 - sum_j w_ij^2 y_j.
The self terms (w_ii = 1) cancel in the force and are subtracted from Z.

The cost is O(N p^2) for the spreading plus O(M log M) for an M-node grid, so
it grows linearly in N where Barnes-Hut grows as N log N.
"""

from __future__ import annotations

import numpy as np

try:  # scipy's FFT is the same pocketfft but can use every core
    from scipy import fft as _fft

    _FFT_KW = {"workers": -1}
except ImportError:  # pragma: no cover - numpy fallback
    _fft = np.fft
    _FFT_KW = {}


def fast_len(n: int) -> int:
    """Smallest 2^a 3^b 5^c >= n, a size pocketfft handles quickly."""
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = p35
            while q < n:
                q *= 2
            best = min(best, q)
            p35 *= 3
        p5 *= 5
    return best


def lagrange_derivatives(x: np.ndarray, p: int) -> np.ndarray:
    """d/dx of the p Lagrange basis polynomials, by the product rule."""
    t = (np.arange(p) + 0.5) / p
    D = np.zeros((x.size, p))
    for k in range(p):
        for m in range(p):
            if m == k:
                continue
            term = np.full(x.size, 1.0 / (t[k] - t[m]))
            for l in range(p):
                if l != k and l != m:
                    term *= (x - t[l]) / (t[k] - t[l])
            D[:, k] += term
    return D


def lagrange_weights(x: np.ndarray, p: int) -> np.ndarray:
    """Weights of the p Lagrange basis polynomials at local coordinate x in [0, 1).

    Nodes sit at (k + 0.5) / p inside the box. Returns (len(x), p).
    """
    t = (np.arange(p) + 0.5) / p
    W = np.ones((x.size, p))
    for k in range(p):
        for m in range(p):
            if m != k:
                W[:, k] *= (x - t[m]) / (t[k] - t[m])
    return W


def n_boxes_for(span: float, min_boxes: int = 50, boxes_per_unit: float = 1.0) -> int:
    """FIt-SNE's default: at least 50 boxes, and at least one per unit of span."""
    return max(min_boxes, int(np.ceil(span * boxes_per_unit)))


def repulsive_fft(
    Y: np.ndarray,
    n_interp: int = 3,
    min_boxes: int = 50,
    boxes_per_unit: float = 1.0,
    n_boxes: int | None = None,
    mode: str = "direct",
):
    """FFT-interpolated (sum_j w_ij^2 (y_i - y_j), Z) for a 2-D embedding.

    mode "direct" convolves four charge grids (1 with K, then 1, y_x and y_y
    with K^2), as FIt-SNE does. mode "gradient" convolves only the first one
    and differentiates the interpolant instead, using
    sum_j w_ij^2 (y_i - y_j) = -1/2 d/dy_i sum_j w_ij:
    three FFTs instead of nine, at one order of accuracy less.
    """
    if mode not in ("direct", "gradient"):
        raise ValueError(f"mode must be 'direct' or 'gradient', got {mode!r}")
    Y = np.asarray(Y, dtype=np.float64)
    n, d = Y.shape
    if d != 2:
        raise ValueError("the FFT method supports 2-D embeddings only")
    p = n_interp
    lo = Y.min(axis=0)
    span = float((Y.max(axis=0) - lo).max())
    span = span if span > 0 else 1e-9
    nb = n_boxes if n_boxes is not None else n_boxes_for(span, min_boxes, boxes_per_unit)
    box = span / nb * (1.0 + 1e-12)
    h = box / p
    m = nb * p  # grid nodes per axis

    rel = (Y - lo) / box
    b = np.minimum(np.floor(rel).astype(np.int64), nb - 1)
    local = rel - b
    wx = lagrange_weights(local[:, 0], p)
    wy = lagrange_weights(local[:, 1], p)
    # flat grid index and weight for each of the p*p nodes of each point
    gx = b[:, 0:1] * p + np.arange(p)[None, :]  # (n, p)
    gy = b[:, 1:2] * p + np.arange(p)[None, :]
    flat = (gx[:, :, None] * m + gy[:, None, :]).reshape(n, p * p)
    wts = (wx[:, :, None] * wy[:, None, :]).reshape(n, p * p)

    # kernels on all grid offsets, laid out circularly for a size-2m FFT
    off = np.arange(-m + 1, m) * h
    o2 = off[:, None] ** 2 + off[None, :] ** 2
    k1 = 1.0 / (1.0 + o2)
    size = fast_len(2 * m - 1)  # linear (not circular) convolution needs >= 2m - 1
    idx = np.arange(-m + 1, m) % size

    def kernel_fft(k):
        c = np.zeros((size, size))
        c[np.ix_(idx, idx)] = k
        return _fft.rfft2(c, **_FFT_KW)

    flat_r, wts_r = flat.ravel(), wts.ravel()

    def spread_fft(charge):
        grid = np.bincount(flat_r, weights=wts_r * np.repeat(charge, p * p), minlength=m * m)
        padded = np.zeros((size, size))
        padded[:m, :m] = grid.reshape(m, m)
        return _fft.rfft2(padded, **_FFT_KW)

    def node_potentials(charge_f, Kf):
        return _fft.irfft2(charge_f * Kf, s=(size, size), **_FFT_KW)[:m, :m].ravel()

    ones_f = spread_fft(np.ones(n))
    pot1 = node_potentials(ones_f, kernel_fft(k1))
    phi_z = np.einsum("ij,ij->i", np.take(pot1, flat), wts)
    F = np.empty((n, 2))
    if mode == "direct":
        K2 = kernel_fft(k1 * k1)
        s2 = np.einsum("ij,ij->i", np.take(node_potentials(ones_f, K2), flat), wts)
        for k in range(2):
            pk = node_potentials(spread_fft(Y[:, k]), K2)
            F[:, k] = Y[:, k] * s2 - np.einsum("ij,ij->i", np.take(pk, flat), wts)
    else:
        dx = lagrange_derivatives(local[:, 0], p) / box
        dy = lagrange_derivatives(local[:, 1], p) / box
        vals = np.take(pot1, flat)
        gx = (dx[:, :, None] * wy[:, None, :]).reshape(n, p * p)
        gy = (wx[:, :, None] * dy[:, None, :]).reshape(n, p * p)
        F[:, 0] = -0.5 * np.einsum("ij,ij->i", vals, gx)
        F[:, 1] = -0.5 * np.einsum("ij,ij->i", vals, gy)
    Z = float(phi_z.sum() - n)
    return F, Z, {"boxes": nb, "grid": m, "fft_size": size}
