"""The Bayesian optimization loop.

1. Evaluate a small Latin hypercube design.
2. Fit a GP to everything seen so far (inputs scaled to the unit cube,
   outputs standardized, hyperparameters refitted every step).
3. Maximize an acquisition function to pick the next point.
4. Evaluate it, add it to the data, repeat.

``BayesOpt`` also has an ask/tell interface (``suggest`` and ``observe``)
for objectives that live outside Python, like a training run.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import acquisition as acq
from . import design
from . import kernels as K
from .gp import GaussianProcess


def default_kernel(dim: int) -> K.Kernel:
    """Scaled Matern 5/2 with one lengthscale per input, plus learned noise."""
    return K.Constant(1.0, bounds=(1e-3, 1e3)) * K.Matern(np.full(dim, 0.3), nu=2.5, bounds=(1e-2, 1e2)) \
        + K.White(1e-4, bounds=(1e-6, 1e-1))


@dataclass
class History:
    X: np.ndarray
    y: np.ndarray
    n_init: int
    seconds: float = 0.0
    kernels: list = field(default_factory=list)

    @property
    def best_so_far(self) -> np.ndarray:
        return np.minimum.accumulate(self.y)

    @property
    def x_best(self) -> np.ndarray:
        return self.X[int(np.argmin(self.y))]

    @property
    def y_best(self) -> float:
        return float(self.y.min())


class BayesOpt:
    def __init__(self, bounds, acquisition: str = "ei", n_init: int | None = None, seed: int = 0,
                 kernel: K.Kernel | None = None, kappa: float = 2.0, xi: float = 0.0,
                 n_random: int = 2000, n_restarts: int = 2, ts_candidates: int = 1000):
        if acquisition not in acq.ACQUISITIONS:
            raise ValueError(f"acquisition must be one of {', '.join(acq.ACQUISITIONS)}")
        self.bounds = design.as_bounds(bounds)
        self.dim = self.bounds.shape[0]
        self.unit = np.array([[0.0, 1.0]] * self.dim)
        self.acquisition = acquisition
        self.n_init = n_init if n_init is not None else max(4, 2 * self.dim)
        self.rng = np.random.default_rng(seed)
        self.kernel = kernel if kernel is not None else default_kernel(self.dim)
        self.kappa, self.xi = kappa, xi
        self.n_random, self.n_restarts, self.ts_candidates = n_random, n_restarts, ts_candidates
        self.U: list[np.ndarray] = []  # inputs in the unit cube
        self.y: list[float] = []
        self._init = design.latin_hypercube(self.n_init, self.unit, self.rng, iters=20)
        self.gp: GaussianProcess | None = None

    # ----- ask / tell ------------------------------------------------------
    def suggest(self) -> np.ndarray:
        if len(self.y) < self.n_init:
            return design.from_unit(self._init[len(self.y)], self.bounds)
        U, y = np.array(self.U), np.array(self.y)
        self.gp = GaussianProcess(self.kernel, n_restarts=self.n_restarts,
                                  seed=int(self.rng.integers(2**31))).fit(U, y)
        self.kernel = self.gp.kernel  # warm start the next fit
        best = float(y.min())
        top = U[np.argsort(y)[: min(5, len(y))]]
        if self.acquisition == "ts":
            C = np.vstack([design.uniform(self.ts_candidates, self.unit, self.rng),
                           np.clip(top[self.rng.integers(len(top), size=self.ts_candidates // 4)]
                                   + 0.05 * self.rng.standard_normal((self.ts_candidates // 4, self.dim)), 0, 1)])
            f = self.gp.sample_y(C, 1, rng=self.rng)[:, 0]
            u = C[int(np.argmin(f))]
        else:
            def score(Uc):
                mu, sd = self.gp.predict(Uc, return_std=True)
                if self.acquisition == "ei":
                    return acq.expected_improvement(mu, sd, best, self.xi)
                if self.acquisition == "pi":
                    return acq.probability_of_improvement(mu, sd, best, self.xi or 0.01 * (np.std(y) or 1.0))
                return acq.lower_confidence_bound(mu, sd, self.kappa)

            u, _ = acq.maximize(score, self.unit, self.rng, n_random=self.n_random, incumbents=top)
        return design.from_unit(u, self.bounds)

    def observe(self, x, y: float) -> None:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.dim:
            raise ValueError(f"expected {self.dim} inputs, got {x.size}")
        if not np.isfinite(y):
            raise ValueError("objective value must be finite")
        self.U.append(design.to_unit(x, self.bounds))
        self.y.append(float(y))

    # ----- the loop --------------------------------------------------------
    def run(self, f: Callable[[np.ndarray], np.ndarray], n_iter: int,
            callback: Callable[[int, np.ndarray, float], None] | None = None) -> History:
        """Evaluate ``f`` (vectorized over rows) for ``n_iter`` points in total,
        the initial design included."""
        t0 = time.perf_counter()
        kernels = []
        for i in range(n_iter):
            x = self.suggest()
            y = float(np.asarray(f(x[None, :])).reshape(-1)[0])
            self.observe(x, y)
            if self.gp is not None and len(self.y) > self.n_init:
                kernels.append(repr(self.gp.kernel))
            if callback:
                callback(i, x, y)
        X = design.from_unit(np.array(self.U), self.bounds)
        return History(X, np.array(self.y), self.n_init, time.perf_counter() - t0, kernels)


def random_search(f, bounds, n_iter: int, seed: int = 0) -> History:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    X = design.uniform(n_iter, bounds, rng)
    y = np.asarray(f(X), dtype=float).reshape(-1)
    return History(X, y, 0, time.perf_counter() - t0)


def optimize(f, bounds, n_iter: int = 30, acquisition: str = "ei", seed: int = 0, **kw) -> History:
    """One-call API: minimize ``f`` over ``bounds`` with ``n_iter`` evaluations."""
    if acquisition == "random":
        return random_search(f, bounds, n_iter, seed)
    return BayesOpt(bounds, acquisition=acquisition, seed=seed, **kw).run(f, n_iter)
