"""Acquisition functions for minimization, and how to maximize them.

Each acquisition takes the GP's posterior mean and standard deviation at
candidate points and returns a score to MAXIMIZE: "how much is it worth
evaluating the objective here?"
"""
from __future__ import annotations

import math

import numpy as np

from . import design, optim

_erfc = np.vectorize(math.erfc, otypes=[float])
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2 * math.pi)


def norm_cdf(z):
    return 0.5 * _erfc(-np.asarray(z, dtype=float) / _SQRT2)


def norm_pdf(z):
    z = np.asarray(z, dtype=float)
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def expected_improvement(mu, sigma, best, xi: float = 0.0):
    """E[max(best - f(x) - xi, 0)] under f(x) ~ N(mu, sigma^2)."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    imp = best - mu - xi
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 0, imp / sigma, 0.0)
    ei = imp * norm_cdf(z) + sigma * norm_pdf(z)
    return np.where(sigma > 0, np.maximum(ei, 0.0), np.maximum(imp, 0.0))


def probability_of_improvement(mu, sigma, best, xi: float = 0.01):
    """P(f(x) < best - xi)."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 0, (best - xi - mu) / sigma, np.where(mu < best - xi, np.inf, -np.inf))
    return norm_cdf(z)


def lower_confidence_bound(mu, sigma, kappa: float = 2.0):
    """Optimism under uncertainty: maximize -(mu - kappa * sigma)."""
    return -(np.asarray(mu, float) - kappa * np.asarray(sigma, float))


ACQUISITIONS = ("ei", "pi", "lcb", "ts")


def maximize(score, bounds, rng: np.random.Generator, n_random: int = 2000,
             incumbents: np.ndarray | None = None, n_polish: int = 3) -> tuple[np.ndarray, float]:
    """Maximize ``score`` (a function of an (n, d) array) over the box.

    Scores a Latin hypercube plus Gaussian perturbations around the best
    points seen so far, then polishes the top few with L-BFGS (central
    difference gradients, the box handled by reparameterization).
    """
    b = design.as_bounds(bounds)
    d = b.shape[0]
    cands = [design.latin_hypercube(n_random, b, rng)]
    if incumbents is not None and len(incumbents):
        width = b[:, 1] - b[:, 0]
        for scale in (0.1, 0.01):
            base = incumbents[rng.integers(len(incumbents), size=n_random // 4)]
            cands.append(np.clip(base + scale * width * rng.standard_normal((len(base), d)), b[:, 0], b[:, 1]))
    C = np.vstack(cands)
    s = score(C)
    order = np.argsort(-s)
    best_x, best_s = C[order[0]].copy(), float(s[order[0]])
    neg = optim.numeric_grad(lambda x: -float(score(x[None, :])[0]))
    # stay a hair inside the box so the reparameterization is finite
    inner = np.column_stack([b[:, 0] - 1e-9 * (b[:, 1] - b[:, 0]), b[:, 1] + 1e-9 * (b[:, 1] - b[:, 0])])
    for i in order[:n_polish]:
        try:
            r = optim.minimize_box(neg, C[i], inner, max_iter=50, gtol=1e-9)
        except ValueError:  # pragma: no cover - score not finite at a scored point
            continue
        x = np.clip(r.x, b[:, 0], b[:, 1])
        v = float(score(x[None, :])[0])
        if v > best_s:
            best_x, best_s = x, v
    return best_x, best_s
