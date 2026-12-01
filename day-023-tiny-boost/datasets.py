"""Seeded toy datasets, plus scikit-learn's bundled sets for the benchmark.

moons, circles and friedman are generated here with NumPy so the library
never needs scikit-learn. breast_cancer and diabetes come from scikit-learn's
bundled copies and are only used by the benchmark and the CLI.
"""

from __future__ import annotations

import numpy as np

CLASSIFICATION = "classification"
REGRESSION = "regression"


def make_moons(n_samples: int = 500, noise: float = 0.25, seed: int = 0):
    """Two interleaving half circles, labels 0 and 1."""
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0.0, np.pi, n_out)
    t_in = np.linspace(0.0, np.pi, n_in)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = np.column_stack([1.0 - np.cos(t_in), 0.5 - np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(scale=noise, size=X.shape)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_circles(n_samples: int = 500, noise: float = 0.1, factor: float = 0.5, seed: int = 0):
    """A small circle inside a large one, labels 0 (outer) and 1 (inner)."""
    if not 0.0 < factor < 1.0:
        raise ValueError("factor must be between 0 and 1")
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0.0, 2 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0.0, 2 * np.pi, n_in, endpoint=False)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = factor * np.column_stack([np.cos(t_in), np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(scale=noise, size=X.shape)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_friedman1(n_samples: int = 1000, n_features: int = 10, noise: float = 1.0, seed: int = 0):
    """Friedman #1 regression: only the first 5 of n_features matter.

    y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + noise
    """
    if n_features < 5:
        raise ValueError("friedman1 needs at least 5 features")
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n_samples, n_features))
    y = (
        10 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20 * (X[:, 2] - 0.5) ** 2
        + 10 * X[:, 3]
        + 5 * X[:, 4]
        + rng.normal(scale=noise, size=n_samples)
    )
    return X, y


def load_breast_cancer():
    """569 tumours, 30 features, binary label (scikit-learn's bundled copy)."""
    from sklearn.datasets import load_breast_cancer as _load

    data = _load()
    return data.data.astype(float), data.target.astype(int), list(data.feature_names)


def load_diabetes():
    """442 patients, 10 features, disease progression (scikit-learn's bundled copy)."""
    from sklearn.datasets import load_diabetes as _load

    data = _load()
    return data.data.astype(float), data.target.astype(float), list(data.feature_names)


DATASETS = {
    "moons": CLASSIFICATION,
    "circles": CLASSIFICATION,
    "friedman": REGRESSION,
    "breast_cancer": CLASSIFICATION,
    "diabetes": REGRESSION,
}


def load(name: str, n_samples: int | None = None, seed: int = 0):
    """Return (X, y, task, feature_names) for a dataset by name."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose from {sorted(DATASETS)}")
    task = DATASETS[name]
    if name == "moons":
        X, y = make_moons(n_samples or 500, seed=seed)
        names = ["x0", "x1"]
    elif name == "circles":
        X, y = make_circles(n_samples or 500, seed=seed)
        names = ["x0", "x1"]
    elif name == "friedman":
        X, y = make_friedman1(n_samples or 1000, seed=seed)
        names = [f"x{i}" for i in range(X.shape[1])]
    elif name == "breast_cancer":
        X, y, names = load_breast_cancer()
    else:
        X, y, names = load_diabetes()
    return X, y, task, names
