"""Scoring functions and a seeded train/test split."""

from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(y_true == y_pred))


def log_loss(y_true, proba, eps: float = 1e-15) -> float:
    """Binary log loss. proba is P(y=1) as a vector, or an (n, 2) array."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 2:
        proba = proba[:, 1]
    p = np.clip(proba, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def rmse(y_true, y_pred) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(diff**2)))


def r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


def train_test_split(X, y, test_size: float = 0.25, seed: int = 0, stratify: bool = False):
    """Shuffle and split. With stratify, each class keeps its share in both halves."""
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(y)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(seed)
    if stratify:
        test_idx = []
        for cls in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == cls))
            test_idx.append(idx[: int(round(len(idx) * test_size))])
        test_idx = np.concatenate(test_idx)
        mask = np.zeros(n, dtype=bool)
        mask[test_idx] = True
        train_idx = rng.permutation(np.flatnonzero(~mask))
        test_idx = rng.permutation(test_idx)
    else:
        order = rng.permutation(n)
        n_test = max(1, int(round(n * test_size)))
        test_idx, train_idx = order[:n_test], order[n_test:]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("split left one side empty")
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
