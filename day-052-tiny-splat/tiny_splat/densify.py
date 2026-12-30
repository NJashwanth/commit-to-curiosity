"""Adaptive density control from the 3DGS paper.

Every few hundred iterations, Gaussians whose average screen-space positional
gradient exceeds a threshold are densified: small ones (under-reconstruction)
are cloned, large ones (over-reconstruction) are split into two samples drawn
from the Gaussian itself, with scales divided by 1.6. Nearly transparent and
oversized Gaussians are pruned, and opacities are periodically reset so that
floaters can fade out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adam import Adam
from .gaussians import Gaussians, inverse_sigmoid, quat_to_rotmat


@dataclass
class DensifyStats:
    grad_accum: np.ndarray
    denom: np.ndarray
    max_radius: np.ndarray

    @classmethod
    def zeros(cls, n: int) -> "DensifyStats":
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))

    def add(self, mean2d_grad: np.ndarray, radius: np.ndarray, visible: np.ndarray,
            width: int, height: int) -> None:
        # gradient in NDC units, the space the paper's 0.0002 threshold is defined in
        g = mean2d_grad * np.array([0.5 * width, 0.5 * height])
        norm = np.linalg.norm(g, axis=1)
        self.grad_accum[visible] += norm[visible]
        self.denom[visible] += 1
        self.max_radius = np.maximum(self.max_radius, np.where(visible, radius, 0))

    def average(self) -> np.ndarray:
        return np.where(self.denom > 0, self.grad_accum / np.maximum(self.denom, 1), 0.0)


def _concat(g: Gaussians, new: Gaussians) -> Gaussians:
    return Gaussians(*(np.concatenate([a, b]) for a, b in
                       zip(g.params().values(), new.params().values())))


def densify_and_prune(g: Gaussians, opt: Adam, stats: DensifyStats, grad_threshold: float,
                      extent: float, rng: np.random.Generator, percent_dense: float = 0.01,
                      min_opacity: float = 0.005, max_screen_radius: float | None = None,
                      max_world_scale: float = 0.1, max_gaussians: int | None = None):
    """One round of clone, split and prune. Returns (gaussians, report dict)."""
    n = len(g)
    avg = stats.average()
    big = avg >= grad_threshold
    max_scale = g.scales.max(axis=1)
    clone = big & (max_scale <= percent_dense * extent)
    split = big & (max_scale > percent_dense * extent)
    if max_gaussians is not None:
        room = max(0, max_gaussians - n)
        for mask, mult in ((clone, 1), (split, 1)):
            idx = np.flatnonzero(mask)
            if len(idx) * mult > room:
                drop = idx[np.argsort(-avg[idx])][room // mult:]
                mask[drop] = False
            room -= int(mask.sum()) * mult

    # clone: an exact copy, which the optimizer then moves along the gradient
    cl = g.subset(clone)

    # split: two samples from N(mean, Sigma), scales / 1.6, replacing the original
    sp_idx = np.flatnonzero(split)
    reps = np.repeat(sp_idx, 2)
    sc = g.scales[reps]
    R = quat_to_rotmat(g.quats[reps])
    offs = np.einsum("nij,nj->ni", R, rng.normal(size=(len(reps), 3)) * sc)
    sp = Gaussians(g.means[reps] + offs, np.log(sc / 1.6), g.quats[reps].copy(),
                   g.opacity_logits[reps].copy(), g.sh[reps].copy())

    g = _concat(_concat(g, cl), sp)
    opt.append(len(cl) + len(sp))
    stats.grad_accum = np.concatenate([stats.grad_accum, np.zeros(len(cl) + len(sp))])
    stats.denom = np.concatenate([stats.denom, np.zeros(len(cl) + len(sp))])
    stats.max_radius = np.concatenate([stats.max_radius, np.zeros(len(cl) + len(sp))])

    # prune: the split originals, transparent ones, and oversized ones
    prune = np.zeros(len(g), dtype=bool)
    prune[sp_idx] = True
    prune |= g.opacities < min_opacity
    if max_screen_radius is not None:
        prune |= stats.max_radius > max_screen_radius
        prune |= g.scales.max(axis=1) > max_world_scale * extent
    keep = ~prune
    g = g.subset(keep)
    opt.keep(keep)
    report = {"cloned": int(clone.sum()), "split": int(split.sum()),
              "pruned": int(prune.sum()) - len(sp_idx), "total": len(g)}
    return g, report


def prune_only(g: Gaussians, opt: Adam, min_opacity: float = 0.005) -> Gaussians:
    keep = g.opacities >= min_opacity
    opt.keep(keep)
    return g.subset(keep)


def reset_opacity(g: Gaussians, opt: Adam, ceiling: float = 0.01) -> None:
    """Clamp every opacity to at most `ceiling` and clear its Adam moments."""
    g.opacity_logits = np.minimum(g.opacity_logits, inverse_sigmoid(ceiling))
    opt.reset("opacity_logits")
