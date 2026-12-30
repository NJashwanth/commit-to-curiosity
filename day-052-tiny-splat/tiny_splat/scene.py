"""A procedural stand-in for NeRF Synthetic: a small ray-traced tabletop.

It writes the same Blender layout (transforms_*.json and RGBA PNGs), so the
loader and trainer cannot tell it apart from a real scene. Objects: a
checkered slab, a striped glossy sphere, a ringed cylinder with a glossy ball
on top and a rotated cube with grid lines, lit by one directional light with
hard shadows. The glossy highlights make the views view-dependent, which is
what the higher SH degrees are for.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .camera import Camera, look_at
from .data import save_png

LIGHT = np.array([0.4, -0.5, 0.8]) / np.linalg.norm([0.4, -0.5, 0.8])
CAMERA_ANGLE_X = 0.6911112070083618  # the lego scene's field of view
RADIUS = 4.0311288


def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


OBJECTS = [
    {"kind": "box", "center": np.array([0.0, 0.0, -0.55]), "half": np.array([0.9, 0.7, 0.1]),
     "rot": np.eye(3), "tex": "checker", "gloss": 0.0},
    {"kind": "sphere", "center": np.array([0.25, 0.15, -0.05]), "r": 0.4, "tex": "stripes", "gloss": 0.6},
    {"kind": "cyl", "center": np.array([-0.45, -0.25, 0.0]), "r": 0.18, "h": 0.45, "tex": "rings", "gloss": 0.0},
    {"kind": "sphere", "center": np.array([-0.45, -0.25, 0.6]), "r": 0.15, "tex": "blue", "gloss": 0.8},
    {"kind": "box", "center": np.array([0.5, -0.4, -0.3]), "half": np.array([0.15, 0.15, 0.15]),
     "rot": _rot_z(30), "tex": "grid", "gloss": 0.2},
]


def _sphere(o, d, obj):
    oc = o - obj["center"]
    b = np.sum(oc * d, 1)
    c = np.sum(oc * oc, 1) - obj["r"] ** 2
    disc = b * b - c
    hit = disc > 0
    sq = np.sqrt(np.maximum(disc, 0))
    t0, t1 = -b - sq, -b + sq
    t = np.where(t0 > 1e-6, t0, t1)
    t = np.where(hit & (t > 1e-6), t, np.inf)
    p = o + np.where(np.isfinite(t), t, 0)[:, None] * d
    n = (p - obj["center"]) / obj["r"]
    return t, n


def _box(o, d, obj):
    R = obj["rot"]
    lo = (o - obj["center"]) @ R  # into the box frame
    ld = d @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(ld) < 1e-12, 1e-12, ld)
        t1 = (-obj["half"] - lo) * inv
        t2 = (obj["half"] - lo) * inv
    tmin = np.minimum(t1, t2).max(1)
    tmax = np.maximum(t1, t2).min(1)
    hit = (tmax >= tmin) & (tmax > 1e-6)
    t = np.where(tmin > 1e-6, tmin, tmax)
    t = np.where(hit, t, np.inf)
    lp = lo + np.where(np.isfinite(t), t, 0)[:, None] * ld
    q = np.abs(lp / obj["half"])
    axis = np.argmax(q, 1)
    ln = np.zeros_like(lp)
    ln[np.arange(len(lp)), axis] = np.sign(lp[np.arange(len(lp)), axis])
    return t, ln @ R.T


def _cyl(o, d, obj):
    c, r, h = obj["center"], obj["r"], obj["h"]
    oc = o - c
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = oc[:, 0] * d[:, 0] + oc[:, 1] * d[:, 1]
    cc = oc[:, 0] ** 2 + oc[:, 1] ** 2 - r * r
    disc = b * b - a * cc
    sq = np.sqrt(np.maximum(disc, 0))
    safe_a = np.where(a < 1e-12, 1e-12, a)
    ts = []
    for tt in ((-b - sq) / safe_a, (-b + sq) / safe_a):
        z = oc[:, 2] + tt * d[:, 2]
        ts.append(np.where((disc > 0) & (tt > 1e-6) & (np.abs(z) <= h), tt, np.inf))
    side = np.minimum(*ts)
    caps = []
    for zc in (-h, h):
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (zc - oc[:, 2]) / np.where(np.abs(d[:, 2]) < 1e-12, 1e-12, d[:, 2])
        px = oc[:, 0] + tt * d[:, 0]
        py = oc[:, 1] + tt * d[:, 1]
        caps.append(np.where((tt > 1e-6) & (px * px + py * py <= r * r), tt, np.inf))
    cap = np.minimum(*caps)
    t = np.minimum(side, cap)
    p = oc + np.where(np.isfinite(t), t, 0)[:, None] * d
    n = np.zeros_like(p)
    is_side = side <= cap
    n[is_side, 0] = p[is_side, 0] / r
    n[is_side, 1] = p[is_side, 1] / r
    n[~is_side, 2] = np.sign(p[~is_side, 2])
    return t, n


def _intersect(o, d):
    best_t = np.full(len(o), np.inf)
    best_n = np.zeros_like(o)
    best_id = np.full(len(o), -1)
    for i, obj in enumerate(OBJECTS):
        t, n = {"sphere": _sphere, "box": _box, "cyl": _cyl}[obj["kind"]](o, d, obj)
        closer = t < best_t
        best_t[closer] = t[closer]
        best_n[closer] = n[closer]
        best_id[closer] = i
    return best_t, best_n, best_id


def _albedo(obj, p):
    lp = (p - obj["center"]) @ obj["rot"] if "rot" in obj else p - obj["center"]
    tex = obj["tex"]
    if tex == "checker":
        k = (np.floor(lp[:, 0] / 0.25) + np.floor(lp[:, 1] / 0.25)) % 2
        return np.where(k[:, None] > 0, [0.95, 0.9, 0.78], [0.12, 0.5, 0.55])
    if tex == "stripes":
        ang = np.arctan2(lp[:, 1], lp[:, 0])
        k = np.floor(ang / (np.pi / 6)) % 2
        return np.where(k[:, None] > 0, [0.95, 0.42, 0.32], [0.98, 0.78, 0.2])
    if tex == "rings":
        k = np.floor(lp[:, 2] / 0.15) % 2
        return np.where(k[:, None] > 0, [0.2, 0.62, 0.3], [0.92, 0.95, 0.9])
    if tex == "grid":
        f = np.abs(lp / obj["half"])
        on_edge = (np.sort(f, 1)[:, 1] > 0.8)
        return np.where(on_edge[:, None], [0.95, 0.95, 0.95], [0.5, 0.3, 0.75])
    return np.tile([0.2, 0.35, 0.9], (len(p), 1))


def trace(o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shade rays. Returns (rgb (N, 3), hit (N,))."""
    t, n, oid = _intersect(o, d)
    hit = np.isfinite(t)
    rgb = np.zeros((len(o), 3))
    if not hit.any():
        return rgb, hit
    p = o[hit] + t[hit, None] * d[hit]
    nh = n[hit]
    nh = np.where(np.sum(nh * d[hit], 1, keepdims=True) > 0, -nh, nh)
    st, _, _ = _intersect(p + 1e-4 * nh, np.tile(LIGHT, (len(p), 1)))
    lit = ~np.isfinite(st)
    diffuse = np.maximum(nh @ LIGHT, 0) * np.where(lit, 1.0, 0.0)
    col = np.zeros((len(p), 3))
    gloss = np.zeros(len(p))
    for i, obj in enumerate(OBJECTS):
        m = oid[hit] == i
        if m.any():
            col[m] = _albedo(obj, p[m])
            gloss[m] = obj["gloss"]
    view = -d[hit]
    half = LIGHT + view
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    spec = gloss * np.maximum(np.sum(nh * half, 1), 0) ** 40 * lit
    rgb[hit] = np.clip(col * (0.3 + 0.7 * diffuse[:, None]) + spec[:, None], 0, 1)
    return rgb, hit


def render_view(cam: Camera, ss: int = 3) -> np.ndarray:
    """RGBA image of the scene, ss x ss supersampled."""
    H, W = cam.height, cam.width
    offs = (np.arange(ss) + 0.5) / ss
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    acc = np.zeros((H * W, 4))
    center = cam.center
    for oy in offs:
        for ox in offs:
            u = xs.ravel() + ox
            v = ys.ravel() + oy
            dc = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones_like(u)], 1)
            dw = dc @ cam.R
            dw /= np.linalg.norm(dw, axis=1, keepdims=True)
            rgb, hit = trace(np.tile(center, (len(dw), 1)), dw)
            acc[:, :3] += rgb * hit[:, None]
            acc[:, 3] += hit
    acc /= ss * ss
    a = acc[:, 3:4]
    acc[:, :3] = np.where(a > 0, acc[:, :3] / np.maximum(a, 1e-12), 0)
    return acc.reshape(H, W, 4)


def _hemisphere_eye(rng):
    az = rng.uniform(0, 2 * np.pi)
    el = np.arcsin(rng.uniform(np.sin(np.radians(5)), np.sin(np.radians(80))))
    return RADIUS * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _camera(eye, res):
    R, t = look_at(eye, np.zeros(3))
    fx = 0.5 * res / np.tan(0.5 * CAMERA_ANGLE_X)
    return Camera(res, res, fx, fx, res / 2, res / 2, R, t)


def generate(out_dir, res: int = 100, counts=(100, 25, 200), seed: int = 0, ss: int = 3) -> Path:
    """Write a procedural scene in NeRF Synthetic layout to out_dir."""
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    for split, count in zip(("train", "val", "test"), counts):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        frames = []
        for i in range(count):
            if split == "test":  # a circle at 30 degrees, like the lego test path
                az = 2 * np.pi * i / count
                el = np.radians(30)
                eye = RADIUS * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            else:
                eye = _hemisphere_eye(rng)
            cam = _camera(eye, res)
            name = f"{split}/r_{i}"
            save_png(out_dir / (name + ".png"), render_view(cam, ss))
            frames.append({"file_path": name, "transform_matrix": cam.to_blender().tolist()})
        (out_dir / f"transforms_{split}.json").write_text(
            json.dumps({"camera_angle_x": CAMERA_ANGLE_X, "frames": frames}, indent=1))
    return out_dir
