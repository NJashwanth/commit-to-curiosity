"""Figures for the README: Kettner's orientation picture (plain floats next
to exact) and a Delaunay triangulation with its Voronoi diagram.

Usage: python scripts/figures.py   (needs numpy and matplotlib)
"""

import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TDEL = os.path.join(ROOT, "target", "release", "tdel")
DOCS = os.path.join(ROOT, "docs")
TMP = tempfile.mkdtemp(prefix="tdel-fig-")


def read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    head, rest = data.split(b"\n", 3)[:3], data.split(b"\n", 3)[3]
    w, h = map(int, head[1].split())
    return np.frombuffer(rest, dtype=np.uint8).reshape(h, w)


def orient_figure():
    prefix = os.path.join(TMP, "og")
    subprocess.run([TDEL, "orient-grid", "--size", "256", "--out", prefix], check=True, capture_output=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, name, title in ((axes[0], "naive", "plain floats"), (axes[1], "exact", "adaptive exact")):
        ax.imshow(read_pgm(f"{prefix}-{name}.pgm"), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"orient2d(p, (12,12), (24,24)): {title}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.02, "p runs over a 256 x 256 grid of doubles one ulp apart from (0.5, 0.5); "
             "dark: left turn, grey: right turn, white: collinear", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(DOCS, "orient.png"), dpi=110)


def voronoi_figure():
    pts_path = os.path.join(TMP, "p.txt")
    tri_path = os.path.join(TMP, "t.txt")
    subprocess.run([TDEL, "gen", "normal", "250", "--seed", "4", "--out", pts_path], check=True, capture_output=True)
    subprocess.run([TDEL, "tri", pts_path, "--out", tri_path], check=True, capture_output=True)
    pts = np.loadtxt(pts_path)
    tris = np.loadtxt(tri_path, dtype=int)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    d = 2 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    b2 = ((b - a) ** 2).sum(1)
    c2 = ((c - a) ** 2).sum(1)
    cx = a[:, 0] + ((c[:, 1] - a[:, 1]) * b2 - (b[:, 1] - a[:, 1]) * c2) / d
    cy = a[:, 1] + ((b[:, 0] - a[:, 0]) * c2 - (c[:, 0] - a[:, 0]) * b2) / d
    owner = {}
    for k, t in enumerate(tris):
        for i in range(3):
            owner[(t[(i + 1) % 3], t[(i + 2) % 3])] = k
    segs = [((cx[k], cy[k]), (cx[owner[(v, u)]], cy[owner[(v, u)]])) for (u, v), k in owner.items() if u < v and (v, u) in owner]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.triplot(pts[:, 0], pts[:, 1], tris, color="#1d4ed8", lw=0.5)
    for p, q in segs:
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#dc2626", lw=0.7)
    ax.plot(pts[:, 0], pts[:, 1], "k.", ms=2.5)
    pad = 0.3
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("250 normal points: Delaunay (blue) and Voronoi (red)")
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "voronoi.png"), dpi=110)


if __name__ == "__main__":
    os.makedirs(DOCS, exist_ok=True)
    orient_figure()
    voronoi_figure()
    print("wrote docs/orient.png and docs/voronoi.png")
