"""Datasets: sklearn's bundled 8x8 digits, and synthetic sets built to test
what t-SNE does and does not preserve."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def digits():
    """The 1,797 8x8 handwritten digits that ship with scikit-learn (64 features)."""
    try:
        from sklearn.datasets import load_digits
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError("the digits dataset needs scikit-learn: pip install scikit-learn") from e
    d = load_digits()
    return d.data.astype(np.float64), d.target.astype(np.int64)


def blobs(n: int = 2000, centers: int = 10, dim: int = 50, spread: float = 1.0, sep: float = 10.0, seed: int = 0):
    """Gaussian clusters with centres drawn uniformly in a cube of side `sep`."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(-sep, sep, size=(centers, dim))
    y = rng.integers(0, centers, size=n)
    return c[y] + spread * rng.standard_normal((n, dim)), y


def sizes(n: int = 600, dim: int = 10, seed: int = 0):
    """Two clusters, one ten times wider than the other (Wattenberg et al. 2016)."""
    rng = np.random.default_rng(seed)
    half = n // 2
    a = rng.standard_normal((half, dim))
    b = 10.0 * rng.standard_normal((n - half, dim))
    b[:, 0] += 100.0
    return np.vstack([a, b]), np.repeat([0, 1], [half, n - half])


def distances(n: int = 600, dim: int = 50, seed: int = 0):
    """Three clusters: two close together, one far away (gaps 10 and 100)."""
    rng = np.random.default_rng(seed)
    k = n // 3
    X = rng.standard_normal((3 * k, dim))
    y = np.repeat([0, 1, 2], k)
    X[y == 1, 0] += 10.0
    X[y == 2, 0] += 100.0
    return X, y


def hierarchy(n: int = 1500, dim: int = 30, seed: int = 0):
    """Three groups of three clusters: structure at two scales."""
    rng = np.random.default_rng(seed)
    groups = rng.uniform(-60, 60, size=(3, dim))
    subs = groups[:, None, :] + rng.uniform(-8, 8, size=(3, 3, dim))
    y = rng.integers(0, 9, size=n)
    return subs.reshape(9, dim)[y] + rng.standard_normal((n, dim)), y


def swiss_roll(n: int = 1500, noise: float = 0.05, seed: int = 0):
    """The classic rolled-up sheet; the label is position along the roll (0 to 9)."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    h = 21 * rng.random(n)
    X = np.column_stack([t * np.cos(t), h, t * np.sin(t)]) + noise * rng.standard_normal((n, 3))
    lab = np.minimum((t - t.min()) / np.ptp(t) * 10, 9).astype(np.int64)
    return X, lab


def rings(n: int = 1000, noise: float = 0.05, seed: int = 0):
    """Two linked rings in 3-D."""
    rng = np.random.default_rng(seed)
    k = n // 2
    a = rng.uniform(0, 2 * np.pi, k)
    b = rng.uniform(0, 2 * np.pi, n - k)
    r1 = np.column_stack([np.cos(a), np.sin(a), np.zeros(k)])
    r2 = np.column_stack([1 + np.cos(b), np.zeros(n - k), np.sin(b)])
    X = np.vstack([r1, r2]) + noise * rng.standard_normal((n, 3))
    return X, np.repeat([0, 1], [k, n - k])


SYNTHETIC = {
    "blobs": blobs,
    "sizes": sizes,
    "distances": distances,
    "hierarchy": hierarchy,
    "swiss": swiss_roll,
    "rings": rings,
}

NAMES = ["digits", *SYNTHETIC]


def load(name: str, n: int | None = None, seed: int = 0):
    """Load a dataset by name, or a .npy / .csv / .txt file of rows.

    For a file, a `labels` column is not assumed; returns (X, None).
    """
    if name == "digits":
        X, y = digits()
        if n is not None:
            X, y = X[:n], y[:n]
        return X, y
    if name in SYNTHETIC:
        kw = {"seed": seed}
        if n is not None:
            kw["n"] = n
        return SYNTHETIC[name](**kw)
    p = Path(name)
    if p.suffix == ".npy" and p.exists():
        return np.load(p).astype(np.float64), None
    if p.suffix in (".csv", ".txt") and p.exists():
        X = np.loadtxt(p, delimiter="," if p.suffix == ".csv" else None, ndmin=2)
        return X.astype(np.float64), None
    raise ValueError(f"unknown dataset {name!r}; use one of {NAMES} or a .npy/.csv file")
