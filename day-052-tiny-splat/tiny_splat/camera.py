"""Pinhole camera: intrinsics, world-to-camera transform and projection.

Camera space follows the OpenCV convention: x right, y down, z forward.
Pixel (i, j) covers [i, i+1) x [j, j+1), so its center sits at (i + 0.5, j + 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray  # (3, 3) world-to-camera rotation
    t: np.ndarray  # (3,) world-to-camera translation

    @property
    def tan_fovx(self) -> float:
        return 0.5 * self.width / self.fx

    @property
    def tan_fovy(self) -> float:
        return 0.5 * self.height / self.fy

    @property
    def center(self) -> np.ndarray:
        """Camera position in world space."""
        return -self.R.T @ self.t

    def world_to_camera(self, points: np.ndarray) -> np.ndarray:
        return points @ self.R.T + self.t

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to pixel coordinates. Returns (uv, depth)."""
        p = self.world_to_camera(points)
        z = p[:, 2]
        safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
        u = self.fx * p[:, 0] / safe + self.cx
        v = self.fy * p[:, 1] / safe + self.cy
        return np.stack([u, v], axis=1), z

    def scaled(self, factor: float) -> "Camera":
        """Same pose, image resized by factor."""
        return Camera(
            int(round(self.width * factor)), int(round(self.height * factor)),
            self.fx * factor, self.fy * factor, self.cx * factor, self.cy * factor,
            self.R.copy(), self.t.copy(),
        )

    @classmethod
    def from_blender(cls, c2w: np.ndarray, width: int, height: int,
                     camera_angle_x: float) -> "Camera":
        """Camera from a NeRF Synthetic (Blender, OpenGL axes) camera-to-world matrix."""
        c2w = np.array(c2w, dtype=np.float64).copy()
        c2w[:3, 1:3] *= -1.0  # OpenGL (y up, z back) -> OpenCV (y down, z forward)
        w2c = np.linalg.inv(c2w)
        fx = 0.5 * width / np.tan(0.5 * camera_angle_x)
        return cls(width, height, fx, fx, width / 2.0, height / 2.0,
                   w2c[:3, :3].copy(), w2c[:3, 3].copy())

    def to_blender(self) -> np.ndarray:
        """Inverse of from_blender: the Blender camera-to-world matrix."""
        w2c = np.eye(4)
        w2c[:3, :3] = self.R
        w2c[:3, 3] = self.t
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1.0
        return c2w


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera (R, t) for a camera at eye looking at target (OpenCV axes)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])  # rows are camera axes in world space
    return R, -R @ eye


def orbit_cameras(n: int, radius: float, elevation_deg: float, width: int,
                  height: int, camera_angle_x: float) -> list[Camera]:
    """n cameras on a circle around the origin, looking at it, z up."""
    cams = []
    fx = 0.5 * width / np.tan(0.5 * camera_angle_x)
    el = np.radians(elevation_deg)
    for k in range(n):
        az = 2.0 * np.pi * k / n
        eye = radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        R, t = look_at(eye, np.zeros(3))
        cams.append(Camera(width, height, fx, fx, width / 2.0, height / 2.0, R, t))
    return cams
