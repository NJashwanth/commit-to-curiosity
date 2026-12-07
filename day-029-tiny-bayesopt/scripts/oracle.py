"""Compare tiny-bayesopt's GP with scikit-learn's GaussianProcessRegressor.

1. Fixed hyperparameters: predictions, standard deviations and log marginal
   likelihoods should agree to rounding error.
2. Fitted hyperparameters: both optimizers maximize the same objective from the
   same starting kernel; compare the log marginal likelihood each reaches.

    pip install scikit-learn scipy
    python scripts/oracle.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process import kernels as S  # noqa: E402

from tbo import kernels as K  # noqa: E402
from tbo.gp import GaussianProcess  # noqa: E402


def pairs():
    yield ("C*RBF+W", K.Constant(1.3) * K.RBF(0.4) + K.White(0.05),
           S.ConstantKernel(1.3) * S.RBF(0.4) + S.WhiteKernel(0.05))
    yield ("C*RBF(ARD)+W", K.Constant(0.7) * K.RBF([0.3, 1.1, 2.0]) + K.White(0.01),
           S.ConstantKernel(0.7) * S.RBF([0.3, 1.1, 2.0]) + S.WhiteKernel(0.01))
    for nu in (0.5, 1.5, 2.5):
        yield (f"C*Matern{nu}+W", K.Constant(2.0) * K.Matern([0.5, 0.8, 1.5], nu=nu) + K.White(0.02),
               S.ConstantKernel(2.0) * S.Matern([0.5, 0.8, 1.5], nu=nu) + S.WhiteKernel(0.02))
    yield ("RQ+W", K.RationalQuadratic(0.6, 1.7) + K.White(0.03),
           S.RationalQuadratic(0.6, 1.7) + S.WhiteKernel(0.03))
    yield ("RBF*Periodic+W", K.RBF(2.0) * K.Periodic(1.0, 0.8) + K.White(0.05),
           S.RBF(2.0) * S.ExpSineSquared(1.0, 0.8) + S.WhiteKernel(0.05))


def sklearn_bounds(kernel):
    """Give every hyperparameter scikit-learn's default bounds, (1e-5, 1e5),
    so both optimizers search exactly the same box."""
    for owner, name in kernel.hyperparameters():
        owner.param_bounds[name] = (1e-5, 1e5)
    return kernel


def dataset(name, rng):
    if "Periodic" in name or name.startswith("RQ"):
        X = rng.uniform(0, 5, size=(60, 1))
        y = np.sin(2 * np.pi * X[:, 0] / 0.8) * np.exp(-0.1 * X[:, 0]) + 0.1 * rng.standard_normal(60)
    else:
        X = rng.uniform(-1, 1, size=(80, 3))
        y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.1 * rng.standard_normal(80)
    return X, y


def main() -> int:
    warnings.filterwarnings("ignore", module="sklearn")  # "close to the bound" notes
    rng = np.random.default_rng(0)
    print("fixed hyperparameters (max absolute difference)\n")
    print(f"{'kernel':<16} {'mean':>10} {'std':>10} {'log ML':>10}")
    worst = 0.0
    for name, ours, theirs in pairs():
        X, y = dataset(name, rng)
        Xs = X + 0.05 * rng.standard_normal(X.shape)
        a = GaussianProcess(ours, optimize=False).fit(X, y)
        b = GaussianProcessRegressor(theirs, optimizer=None, normalize_y=True).fit(X, y)
        m1, s1 = a.predict(Xs, return_std=True)
        m2, s2 = b.predict(Xs, return_std=True)
        dm, ds = np.abs(m1 - m2).max(), np.abs(s1 - s2).max()
        dl = abs(a.log_marginal_likelihood() - b.log_marginal_likelihood_value_)
        worst = max(worst, dm, ds, dl)
        print(f"{name:<16} {dm:10.1e} {ds:10.1e} {dl:10.1e}")

    print("\nfitted hyperparameters (same start and bounds, 4 random restarts each)\n")
    print(f"{'kernel':<16} {'tbo log ML':>11} {'sklearn':>11} {'tbo s':>7} {'sklearn s':>10}")
    wins = ties = 0
    for name, ours, theirs in pairs():
        X, y = dataset(name, np.random.default_rng(1))
        t0 = time.perf_counter()
        a = GaussianProcess(sklearn_bounds(ours), n_restarts=4, seed=0).fit(X, y)
        ta = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = GaussianProcessRegressor(theirs, n_restarts_optimizer=4, normalize_y=True, random_state=0).fit(X, y)
        tb = time.perf_counter() - t0
        la, lb = a.log_marginal_likelihood(), b.log_marginal_likelihood_value_
        if abs(la - lb) < 1e-3:
            ties += 1
        elif la > lb:
            wins += 1
        print(f"{name:<16} {la:11.4f} {lb:11.4f} {ta:7.2f} {tb:10.2f}")
    n = len(list(pairs()))
    print(f"\nfixed: worst difference {worst:.1e}")
    print(f"fitted: tbo reached a higher log ML on {wins}, the same on {ties}, lower on {n - wins - ties} of {n}")
    return 0 if worst < 1e-8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
