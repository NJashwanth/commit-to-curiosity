"""Space-filling designs and box helpers.

A box is an array of shape (d, 2) holding [low, high] per dimension.
"""
from __future__ import annotations

import numpy as np


def as_bounds(bounds) -> np.ndarray:
    b = np.asarray(bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("bounds must have shape (d, 2)")
    if np.any(b[:, 1] <= b[:, 0]):
        raise ValueError("every upper bound must be greater than its lower bound")
    return b


def to_unit(x: np.ndarray, bounds) -> np.ndarray:
    b = as_bounds(bounds)
    return (np.asarray(x, dtype=float) - b[:, 0]) / (b[:, 1] - b[:, 0])


def from_unit(u: np.ndarray, bounds) -> np.ndarray:
    b = as_bounds(bounds)
    return b[:, 0] + np.asarray(u, dtype=float) * (b[:, 1] - b[:, 0])


def uniform(n: int, bounds, rng: np.random.Generator) -> np.ndarray:
    b = as_bounds(bounds)
    return from_unit(rng.random((n, b.shape[0])), b)


def latin_hypercube(n: int, bounds, rng: np.random.Generator, iters: int = 0) -> np.ndarray:
    """Latin hypercube sample: each axis is cut into n strata and every stratum
    holds exactly one point. With ``iters`` > 0, keep the candidate with the
    largest minimum pairwise distance (maximin) among ``iters`` + 1 draws."""
    b = as_bounds(bounds)
    if n < 1:
        raise ValueError("n must be at least 1")
    d = b.shape[0]

    def draw() -> np.ndarray:
        u = np.empty((n, d))
        for j in range(d):
            u[:, j] = (rng.permutation(n) + rng.random(n)) / n
        return u

    best = draw()
    if iters > 0 and n > 1:
        best_score = _min_dist(best)
        for _ in range(iters):
            cand = draw()
            score = _min_dist(cand)
            if score > best_score:
                best, best_score = cand, score
    return from_unit(best, b)


def _min_dist(u: np.ndarray) -> float:
    diff = u[:, None, :] - u[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(d2.min()))
