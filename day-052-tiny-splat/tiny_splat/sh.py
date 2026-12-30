"""Real spherical harmonics up to degree 3, as used by 3D Gaussian Splatting.

The constants and signs follow the reference implementation (from Plenoxels),
so the basis is orthonormal on the unit sphere. Colors are SH . basis + 0.5,
clamped at zero.
"""

from __future__ import annotations

import numpy as np

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
      0.3731763325901154, -0.4570457994644658, 1.445305721320277,
      -0.5900435899266435)


def num_coeffs(degree: int) -> int:
    return (degree + 1) ** 2


def basis(dirs: np.ndarray, degree: int = 3) -> np.ndarray:
    """SH basis at unit directions (N, 3) -> (N, (degree+1)^2)."""
    return basis_and_grad(dirs, degree)[0]


def basis_and_grad(dirs: np.ndarray, degree: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Basis (N, K) and its derivative with respect to x, y, z (N, K, 3).

    The derivative treats x, y, z as independent; chain through the
    normalization separately.
    """
    if not 0 <= degree <= 3:
        raise ValueError("SH degree must be 0..3")
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    n = dirs.shape[0]
    K = num_coeffs(degree)
    B = np.zeros((n, K), dtype=dirs.dtype)
    D = np.zeros((n, K, 3), dtype=dirs.dtype)
    B[:, 0] = C0
    if degree >= 1:
        B[:, 1] = -C1 * y
        B[:, 2] = C1 * z
        B[:, 3] = -C1 * x
        D[:, 1, 1] = -C1
        D[:, 2, 2] = C1
        D[:, 3, 0] = -C1
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        B[:, 4] = C2[0] * x * y
        B[:, 5] = C2[1] * y * z
        B[:, 6] = C2[2] * (2 * zz - xx - yy)
        B[:, 7] = C2[3] * x * z
        B[:, 8] = C2[4] * (xx - yy)
        D[:, 4] = C2[0] * np.stack([y, x, 0 * x], 1)
        D[:, 5] = C2[1] * np.stack([0 * x, z, y], 1)
        D[:, 6] = C2[2] * np.stack([-2 * x, -2 * y, 4 * z], 1)
        D[:, 7] = C2[3] * np.stack([z, 0 * x, x], 1)
        D[:, 8] = C2[4] * np.stack([2 * x, -2 * y, 0 * x], 1)
    if degree >= 3:
        B[:, 9] = C3[0] * y * (3 * xx - yy)
        B[:, 10] = C3[1] * x * y * z
        B[:, 11] = C3[2] * y * (4 * zz - xx - yy)
        B[:, 12] = C3[3] * z * (2 * zz - 3 * xx - 3 * yy)
        B[:, 13] = C3[4] * x * (4 * zz - xx - yy)
        B[:, 14] = C3[5] * z * (xx - yy)
        B[:, 15] = C3[6] * x * (xx - 3 * yy)
        D[:, 9] = C3[0] * np.stack([6 * x * y, 3 * xx - 3 * yy, 0 * x], 1)
        D[:, 10] = C3[1] * np.stack([y * z, x * z, x * y], 1)
        D[:, 11] = C3[2] * np.stack([-2 * x * y, 4 * zz - xx - 3 * yy, 8 * y * z], 1)
        D[:, 12] = C3[3] * np.stack([-6 * x * z, -6 * y * z, 6 * zz - 3 * xx - 3 * yy], 1)
        D[:, 13] = C3[4] * np.stack([4 * zz - 3 * xx - yy, -2 * x * y, 8 * x * z], 1)
        D[:, 14] = C3[5] * np.stack([2 * x * z, -2 * y * z, xx - yy], 1)
        D[:, 15] = C3[6] * np.stack([3 * xx - 3 * yy, -6 * x * y, 0 * x], 1)
    return B, D


def rgb_to_sh(rgb: np.ndarray) -> np.ndarray:
    """DC coefficient that reproduces rgb (before the +0.5 offset)."""
    return (rgb - 0.5) / C0


def sh_to_color(sh: np.ndarray, means: np.ndarray, campos: np.ndarray,
                degree: int) -> tuple[np.ndarray, dict]:
    """View-dependent color for each Gaussian.

    sh: (N, 16, 3) coefficients, means: (N, 3), campos: (3,).
    Returns colors (N, 3) and a cache for sh_backward.
    """
    v = means - campos
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    d = v / norm
    B, D = basis_and_grad(d, degree)
    K = B.shape[1]
    raw = np.einsum("nk,nkc->nc", B, sh[:, :K, :]) + 0.5
    clamped = raw < 0
    color = np.where(clamped, 0.0, raw)
    return color, {"B": B, "D": D, "d": d, "norm": norm, "clamped": clamped, "K": K}


def sh_backward(dcolor: np.ndarray, sh: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of the loss with respect to SH coefficients and means."""
    g = np.where(cache["clamped"], 0.0, dcolor)
    K = cache["K"]
    dsh = np.zeros_like(sh)
    dsh[:, :K, :] = cache["B"][:, :, None] * g[:, None, :]
    # dL/d(unit dir) = sum_k (sh_k . g) dB_k/dd
    w = np.einsum("nkc,nc->nk", sh[:, :K, :], g)
    ddir = np.einsum("nk,nkj->nj", w, cache["D"])
    d = cache["d"]
    dmeans = (ddir - d * np.sum(ddir * d, axis=1, keepdims=True)) / cache["norm"]
    return dsh, dmeans
