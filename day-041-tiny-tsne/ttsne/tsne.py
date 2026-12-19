"""The t-SNE optimizer.

The schedule is sklearn's, step for step, so the two can be compared run
against run:

* 250 iterations of early exaggeration (P multiplied by 12) with momentum 0.5,
  which lets clusters form and move past each other;
* then plain P with momentum 0.8 until max_iter, stopping early when the KL
  (checked every 50 iterations) has not improved for 300 iterations or the
  gradient norm falls below 1e-7.

Each step is gradient descent with momentum and per-coordinate gains (the
delta-bar-delta rule from Jacobs, 1988): a coordinate whose gradient keeps
its sign speeds up by +0.2, one that flips slows down by x0.8, never below
0.01. The learning rate defaults to max(N / 12 / 4, 50) as in sklearn, after
Belkina et al. (2019) showed that a fixed 200 is far too small for big N.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import affinity
from .gradient import combine, kl_exact, kl_sparse_exact

METHODS = ("exact", "bh", "fft", "sparse-exact")


def pca_init(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """PCA scores scaled so the first column has standard deviation 1e-4.

    Signs follow sklearn's svd_flip: in each component, the coefficient with
    the largest absolute value is positive.
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Vt = Vt[:n_components]
    big = np.argmax(np.abs(Vt), axis=1)
    Vt *= np.sign(Vt[np.arange(Vt.shape[0]), big])[:, None]
    S = Xc @ Vt.T
    sd = np.std(S[:, 0])
    if sd < 1e-12:
        raise ValueError("input data is constant; PCA initialization is not meaningful")
    return S / sd * 1e-4


@dataclass
class Snapshot:
    iteration: int
    kl: float
    grad_norm: float
    seconds: float


@dataclass
class Result:
    embedding: np.ndarray
    kl: float
    n_iter: int
    history: list = field(default_factory=list)  # Snapshot every n_iter_check
    frames: list = field(default_factory=list)  # (iteration, Y copy) when record_every is set
    timings: dict = field(default_factory=dict)


class TSNE:
    """t-SNE with exact, Barnes-Hut or FFT-interpolated gradients.

    method: "exact" (dense P, O(N^2), any degrees of freedom),
            "bh" (sparse P + Barnes-Hut, `theta`),
            "fft" (sparse P + FFT interpolation, 2-D only),
            "sparse-exact" (sparse P + exact O(N^2) repulsion, a reference).
    """

    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        early_exaggeration: float = 12.0,
        learning_rate="auto",
        max_iter: int = 1000,
        n_iter_without_progress: int = 300,
        min_grad_norm: float = 1e-7,
        method: str = "fft",
        theta: float = 0.5,
        n_interp: int = 3,
        fft_mode: str = "direct",
        init="pca",
        dof: float = 1.0,
        random_state: int | None = 0,
        exploration_iter: int = 250,
        n_iter_check: int = 50,
        record_every: int = 0,
        callback=None,
        verbose: bool = False,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if method != "exact" and dof != 1.0:
            raise ValueError("only the exact method supports dof != 1")
        if method == "fft" and n_components != 2:
            raise ValueError("the FFT method supports 2-D embeddings only")
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.method = method
        self.theta = theta
        self.n_interp = n_interp
        self.fft_mode = fft_mode
        self.init = init
        self.dof = dof
        self.random_state = random_state
        self.exploration_iter = exploration_iter
        self.n_iter_check = n_iter_check
        self.record_every = record_every
        self.callback = callback
        self.verbose = verbose

    # --- pieces -------------------------------------------------------------
    def affinities(self, X):
        if self.method == "exact":
            return affinity.joint_probabilities(X, self.perplexity)
        return affinity.joint_probabilities_nn(X, self.perplexity)

    def initial_embedding(self, X, n):
        if isinstance(self.init, np.ndarray):
            Y = np.array(self.init, dtype=np.float64)
            if Y.shape != (n, self.n_components):
                raise ValueError(f"init must have shape {(n, self.n_components)}, got {Y.shape}")
            return Y
        if self.init == "pca":
            return pca_init(X, self.n_components)
        if self.init == "random":
            rng = np.random.default_rng(self.random_state)
            return 1e-4 * rng.standard_normal((n, self.n_components))
        raise ValueError(f"init must be 'pca', 'random' or an array, got {self.init!r}")

    def objective(self, Y, P, compute_error):
        if self.method == "exact":
            return kl_exact(Y, P, self.dof, compute_error)
        if self.method == "sparse-exact":
            return kl_sparse_exact(Y, P, compute_error)
        if self.method == "bh":
            from .bh import repulsive_bh

            F, Z = repulsive_bh(Y, self.theta)
        else:
            from .fft import repulsive_fft

            F, Z, _ = repulsive_fft(Y, self.n_interp, mode=self.fft_mode)
        return combine(Y, P, F, Z, compute_error)

    # --- optimization -------------------------------------------------------
    def _descend(self, Y, P, it, max_iter, momentum, n_without_progress, lr, res, t0):
        """sklearn's _gradient_descent: momentum, gains, checks every n_iter_check."""
        p = Y.ravel().copy()
        update = np.zeros_like(p)
        gains = np.ones_like(p)
        error = np.finfo(float).max
        best_error = np.finfo(float).max
        best_iter = i = it
        shape = Y.shape
        for i in range(it, max_iter):
            check = (i + 1) % self.n_iter_check == 0
            error, grad = self.objective(p.reshape(shape), P, check or i == max_iter - 1)
            grad = grad.ravel()
            inc = update * grad < 0.0
            gains[inc] += 0.2
            gains[~inc] *= 0.8
            np.clip(gains, 0.01, np.inf, out=gains)
            grad *= gains
            update = momentum * update - lr * grad
            p += update
            if self.record_every and (i + 1) % self.record_every == 0:
                res.frames.append((i + 1, p.reshape(shape).copy()))
            if check:
                gn = float(np.linalg.norm(grad))
                res.history.append(Snapshot(i + 1, float(error), gn, time.perf_counter() - t0))
                if self.verbose:
                    print(f"[ttsne] iteration {i + 1}: KL {error:.6f}, grad norm {gn:.3e}")
                if self.callback is not None:
                    self.callback(i + 1, p.reshape(shape), error)
                if error < best_error:
                    best_error, best_iter = error, i
                elif i - best_iter > n_without_progress:
                    break
                if gn <= self.min_grad_norm:
                    break
        return p.reshape(shape), float(error), i

    def fit(self, X=None, P=None) -> Result:
        """Embed X (or a precomputed P together with init as an array)."""
        t0 = time.perf_counter()
        timings = {}
        if P is None:
            X = np.asarray(X, dtype=np.float64)
            P = self.affinities(X)
        n = P.n if isinstance(P, affinity.SparseP) else P.shape[0]
        timings["affinities"] = time.perf_counter() - t0
        Y = self.initial_embedding(X, n)
        if self.learning_rate == "auto":
            lr = max(n / self.early_exaggeration / 4.0, 50.0)
        else:
            lr = float(self.learning_rate)
        self.learning_rate_ = lr
        res = Result(embedding=Y, kl=float("nan"), n_iter=0)
        if self.record_every:
            res.frames.append((0, Y.copy()))
        t1 = time.perf_counter()
        ex = self.early_exaggeration
        Pex = P.scaled(ex) if isinstance(P, affinity.SparseP) else P * ex
        Y, kl, it = self._descend(Y, Pex, 0, self.exploration_iter, 0.5, self.exploration_iter, lr, res, t1)
        res.kl_exaggerated = kl
        remaining = self.max_iter - self.exploration_iter
        if it < self.exploration_iter or remaining > 0:
            Y, kl, it = self._descend(Y, P, it + 1, self.max_iter, 0.8, self.n_iter_without_progress, lr, res, t1)
        timings["optimize"] = time.perf_counter() - t1
        timings["total"] = time.perf_counter() - t0
        res.embedding, res.kl, res.n_iter, res.timings = Y, kl, it, timings
        return res

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).embedding
