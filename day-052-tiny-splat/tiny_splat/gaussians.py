"""The trainable parameters of a Gaussian splat scene.

Each Gaussian stores a mean, log-scales, an unnormalized quaternion (w, x, y, z),
an opacity logit and 16 RGB spherical harmonic coefficients (degree 3).
Activations: scale = exp(log_scale), opacity = sigmoid(logit), rotation =
normalized quaternion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sh import rgb_to_sh

PARAM_NAMES = ("means", "log_scales", "quats", "opacity_logits", "sh")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def inverse_sigmoid(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1.0 - p))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) from quaternions (N, 4) in (w, x, y, z) order."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


@dataclass
class Gaussians:
    means: np.ndarray
    log_scales: np.ndarray
    quats: np.ndarray
    opacity_logits: np.ndarray
    sh: np.ndarray
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return self.means.shape[0]

    @property
    def scales(self) -> np.ndarray:
        return np.exp(self.log_scales)

    @property
    def opacities(self) -> np.ndarray:
        return sigmoid(self.opacity_logits)

    @property
    def rotations(self) -> np.ndarray:
        return quat_to_rotmat(self.quats)

    def params(self) -> dict:
        return {name: getattr(self, name) for name in PARAM_NAMES}

    def set_params(self, params: dict) -> None:
        for name in PARAM_NAMES:
            setattr(self, name, params[name])

    def copy(self) -> "Gaussians":
        return Gaussians(*(getattr(self, n).copy() for n in PARAM_NAMES))

    def subset(self, mask: np.ndarray) -> "Gaussians":
        return Gaussians(*(getattr(self, n)[mask].copy() for n in PARAM_NAMES))

    def save(self, path) -> None:
        np.savez_compressed(path, **self.params())

    @classmethod
    def load(cls, path) -> "Gaussians":
        with np.load(path) as f:
            return cls(*(f[n].astype(np.float64) for n in PARAM_NAMES))


def knn_mean_sq_dist(points: np.ndarray, k: int = 3, chunk: int = 2048) -> np.ndarray:
    """Mean squared distance to the k nearest other points (brute force, chunked)."""
    n = points.shape[0]
    out = np.empty(n)
    sq = np.sum(points ** 2, axis=1)
    kk = min(k, max(n - 1, 1))
    for s in range(0, n, chunk):
        p = points[s:s + chunk]
        d2 = sq[s:s + chunk, None] + sq[None, :] - 2.0 * p @ points.T
        d2[np.arange(p.shape[0]), np.arange(s, s + p.shape[0])] = np.inf
        if n == 1:
            out[s:s + chunk] = 1.0
            continue
        part = np.partition(d2, kk - 1, axis=1)[:, :kk]
        out[s:s + chunk] = np.maximum(part, 1e-7).mean(axis=1)
    return out


def random_init(n: int, bbox_min, bbox_max, rng: np.random.Generator,
                opacity: float = 0.1) -> Gaussians:
    """Random points in a box, as 3DGS does for NeRF Synthetic scenes.

    Colors are random, scales are set from the distance to the 3 nearest
    neighbours, rotations are identity and opacities start at 0.1.
    """
    lo = np.asarray(bbox_min, dtype=np.float64)
    hi = np.asarray(bbox_max, dtype=np.float64)
    means = lo + rng.random((n, 3)) * (hi - lo)
    dist2 = knn_mean_sq_dist(means)
    log_scales = np.repeat(np.log(np.sqrt(dist2))[:, None], 3, axis=1)
    quats = np.zeros((n, 4))
    quats[:, 0] = 1.0
    sh = np.zeros((n, 16, 3))
    sh[:, 0, :] = rgb_to_sh(rng.random((n, 3)))
    logits = np.full(n, float(inverse_sigmoid(opacity)))
    return Gaussians(means, log_scales, quats, logits, sh)
