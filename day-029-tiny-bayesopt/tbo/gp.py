"""Gaussian process regression.

The posterior at test points X* given data (X, y) and kernel k is

    mean = K*^T K^-1 y        cov = K** - K*^T K^-1 K*

computed through a Cholesky factor K + jitter*I = L L^T. Hyperparameters are
fitted by maximizing the log marginal likelihood

    log p(y | X, theta) = -1/2 y^T K^-1 y - sum(log diag L) - n/2 log(2 pi)

whose gradient is 1/2 tr((a a^T - K^-1) dK/dtheta) with a = K^-1 y.
"""
from __future__ import annotations

import numpy as np

from . import optim
from .kernels import Kernel

_LOG2PI = np.log(2 * np.pi)


class NotFittedError(RuntimeError):
    pass


class GaussianProcess:
    def __init__(self, kernel: Kernel, jitter: float = 1e-10, normalize_y: bool = True,
                 optimize: bool = True, n_restarts: int = 3, seed: int | None = 0):
        self.kernel = kernel.clone()
        self.jitter = jitter
        self.normalize_y = normalize_y
        self.optimize = optimize
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)
        self.X = None
        self.fit_report: dict = {}

    # ----- fitting ---------------------------------------------------------
    def fit(self, X, y) -> "GaussianProcess":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(X) != len(y):
            raise ValueError("X and y have different lengths")
        if len(X) == 0:
            raise ValueError("need at least one observation")
        self.X = X
        if self.normalize_y:
            self.y_mean = float(y.mean())
            self.y_std = float(y.std()) or 1.0
        else:
            self.y_mean, self.y_std = 0.0, 1.0
        self.y = (y - self.y_mean) / self.y_std
        if self.optimize and self.kernel.n_params > 0:
            self._optimize_hyperparameters()
        self._factor()
        return self

    def _factor(self) -> None:
        K = self.kernel(self.X)
        self.L = _cholesky(K, self.jitter)
        self.alpha = _cho_solve(self.L, self.y)

    def log_marginal_likelihood(self, theta=None, eval_gradient: bool = False):
        """LML of the (normalized) training targets at ``theta`` (default: current)."""
        if self.X is None:
            raise NotFittedError("call fit() first")
        kernel = self.kernel
        if theta is not None:
            kernel = self.kernel.clone()
            kernel.theta = theta
        if eval_gradient:
            K, dK = kernel(self.X, eval_gradient=True)
        else:
            K = kernel(self.X)
        try:
            L = _cholesky(K, self.jitter)
        except np.linalg.LinAlgError:
            return (-np.inf, np.zeros(kernel.n_params)) if eval_gradient else -np.inf
        a = _cho_solve(L, self.y)
        n = len(self.y)
        lml = -0.5 * self.y @ a - np.log(np.diag(L)).sum() - 0.5 * n * _LOG2PI
        if not eval_gradient:
            return float(lml)
        Kinv = _cho_solve(L, np.eye(n))
        inner = np.outer(a, a) - Kinv
        grad = 0.5 * np.einsum("ij,jik->k", inner, dK)
        return float(lml), grad

    def _optimize_hyperparameters(self) -> None:
        bounds = self.kernel.bounds

        def neg(theta):
            v, g = self.log_marginal_likelihood(theta, eval_gradient=True)
            return (np.inf, g) if not np.isfinite(v) else (-v, -g)

        starts = [np.clip(self.kernel.theta, bounds[:, 0], bounds[:, 1])]
        for _ in range(self.n_restarts):
            starts.append(self.rng.uniform(bounds[:, 0], bounds[:, 1]))
        best = None
        runs = []
        for t0 in starts:
            if not np.isfinite(neg(t0)[0]):
                continue
            r = optim.minimize_box(neg, t0, bounds, max_iter=200)
            runs.append(-r.f)
            if best is None or r.f < best.f:
                best = r
        if best is not None:
            self.kernel.theta = best.x
        self.fit_report = {"restarts": len(starts), "lml_per_start": runs,
                           "lml": None if best is None else -best.f}

    # ----- prediction ------------------------------------------------------
    def predict(self, Xs, return_std: bool = False, return_cov: bool = False):
        Xs = np.atleast_2d(np.asarray(Xs, dtype=float))
        if self.X is None:  # the prior
            mean = np.zeros(len(Xs))
            if return_cov:
                return mean, self.kernel(Xs)
            if return_std:
                return mean, np.sqrt(np.maximum(self.kernel.diag(Xs), 0))
            return mean
        Ks = self.kernel(self.X, Xs)
        mean = Ks.T @ self.alpha * self.y_std + self.y_mean
        if return_cov:
            v = _tri_solve(self.L, Ks)
            cov = (self.kernel(Xs) - v.T @ v) * self.y_std**2
            return mean, cov
        if return_std:
            v = _tri_solve(self.L, Ks)
            var = self.kernel.diag(Xs) - np.einsum("ij,ij->j", v, v)
            return mean, np.sqrt(np.maximum(var, 0.0)) * self.y_std
        return mean

    def sample_y(self, Xs, n_samples: int = 1, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw functions from the posterior (or prior before fit); shape (len(Xs), n_samples)."""
        rng = rng or self.rng
        mean, cov = self.predict(Xs, return_cov=True)
        L = _cholesky(0.5 * (cov + cov.T), 1e-10 * max(1.0, float(np.mean(np.diag(cov)))))
        return mean[:, None] + L @ rng.standard_normal((len(mean), n_samples))


def _cholesky(K: np.ndarray, jitter: float) -> np.ndarray:
    """Cholesky of K + jitter*I. If that fails, retry with jitter growing tenfold
    from 1e-10 of the mean diagonal, as most GP libraries do."""
    n = len(K)
    I = np.eye(n)
    try:
        return np.linalg.cholesky(K + jitter * I)
    except np.linalg.LinAlgError:
        pass
    scale = max(float(np.mean(np.diag(K))), 1e-300) if n else 1.0
    j = max(jitter, 1e-10 * scale)
    for _ in range(8):
        try:
            return np.linalg.cholesky(K + j * I)
        except np.linalg.LinAlgError:
            j *= 10
    raise np.linalg.LinAlgError("matrix is not positive definite even with jitter")


def _tri_solve(L: np.ndarray, B: np.ndarray, lower: bool = True) -> np.ndarray:
    """Solve L x = B for lower-triangular L (or L^T x = B with lower=False)."""
    # np.linalg.solve ignores the structure but is fast enough at GP sizes here
    # and keeps the package free of SciPy.
    return np.linalg.solve(L if lower else L.T, B)


def _cho_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _tri_solve(L, _tri_solve(L, b), lower=False)
