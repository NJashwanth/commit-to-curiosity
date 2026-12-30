"""3D covariance and EWA projection of Gaussians to screen space.

Sigma = R S S^T R^T, with R from the quaternion and S = diag(scale).
Following Zwicker et al.'s EWA splatting, the 2D covariance is
Sigma' = J W Sigma W^T J^T, where W is the world-to-camera rotation and J the
Jacobian of the perspective projection at the Gaussian's center. A 0.3 px^2
low-pass filter is added to the diagonal, as in the 3DGS reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .gaussians import Gaussians, quat_to_rotmat

NEAR = 0.2
LOW_PASS = 0.3
FOV_CLAMP = 1.3


def build_cov3d(log_scales: np.ndarray, quats: np.ndarray):
    """Sigma = (R S)(R S)^T. Returns (cov3d, R, scales)."""
    s = np.exp(log_scales)
    R = quat_to_rotmat(quats)
    L = R * s[:, None, :]
    return L @ np.transpose(L, (0, 2, 1)), R, s


@dataclass
class Projection:
    t: np.ndarray        # (N, 3) camera-space centers
    mean2d: np.ndarray   # (N, 2) pixel coordinates
    depth: np.ndarray    # (N,)
    J: np.ndarray        # (N, 2, 3) projection Jacobian
    in_fov: np.ndarray   # (N, 2) bool: x/z and y/z not clamped when building J
    ratio: np.ndarray    # (N, 2) clamped x/z, y/z
    R: np.ndarray        # (N, 3, 3) Gaussian rotations
    scales: np.ndarray   # (N, 3)
    cov3d: np.ndarray    # (N, 3, 3)
    M: np.ndarray        # (N, 3, 3) W Sigma W^T
    cov2d: np.ndarray    # (N, 2, 2) including the low-pass term
    conic: np.ndarray    # (N, 2, 2) inverse of cov2d
    radius: np.ndarray   # (N,) int pixels, 0 when culled
    visible: np.ndarray  # (N,) bool


def project_gaussians(g: Gaussians, cam: Camera) -> Projection:
    t = cam.world_to_camera(g.means)
    tz = t[:, 2]
    in_front = tz > NEAR
    z = np.where(in_front, tz, 1.0)
    u = cam.fx * t[:, 0] / z + cam.cx
    v = cam.fy * t[:, 1] / z + cam.cy
    mean2d = np.stack([u, v], axis=1)

    limx = FOV_CLAMP * cam.tan_fovx
    limy = FOV_CLAMP * cam.tan_fovy
    rx_raw = t[:, 0] / z
    ry_raw = t[:, 1] / z
    rx = np.clip(rx_raw, -limx, limx)
    ry = np.clip(ry_raw, -limy, limy)
    in_fov = np.stack([np.abs(rx_raw) <= limx, np.abs(ry_raw) <= limy], axis=1)
    n = len(g)
    J = np.zeros((n, 2, 3))
    J[:, 0, 0] = cam.fx / z
    J[:, 0, 2] = -cam.fx * rx / z
    J[:, 1, 1] = cam.fy / z
    J[:, 1, 2] = -cam.fy * ry / z

    cov3d, R, s = build_cov3d(g.log_scales, g.quats)
    W = cam.R
    M = W @ cov3d @ W.T
    cov2d = J @ M @ np.transpose(J, (0, 2, 1))
    cov2d[:, 0, 0] += LOW_PASS
    cov2d[:, 1, 1] += LOW_PASS

    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    ok = in_front & (det > 0)
    inv_det = np.where(ok, 1.0 / np.where(det > 0, det, 1.0), 0.0)
    conic = np.empty((n, 2, 2))
    conic[:, 0, 0] = c * inv_det
    conic[:, 0, 1] = -b * inv_det
    conic[:, 1, 0] = -b * inv_det
    conic[:, 1, 1] = a * inv_det

    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(0.1, mid * mid - det))
    radius = np.where(ok, np.ceil(3.0 * np.sqrt(np.maximum(lam, 0.0))), 0).astype(np.int64)
    return Projection(t, mean2d, tz, J, in_fov, np.stack([rx, ry], 1), R, s,
                      cov3d, M, cov2d, conic, radius, ok)
