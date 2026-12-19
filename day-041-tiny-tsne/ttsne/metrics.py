"""How good is an embedding? Neighbourhood measures that need no labels, and a
few that use them."""

from __future__ import annotations

import numpy as np

from .affinity import MACHINE_EPSILON, SparseP, knn


def _ranks_of_neighbors(X: np.ndarray, rows: np.ndarray, cols: np.ndarray, chunk: int = 512):
    """Rank (1 = nearest) of point cols[r] among rows[r]'s neighbours in X."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    xx = np.einsum("ij,ij->i", X, X)
    out = np.empty(rows.size, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    r_sorted = rows[order]
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        lo, hi = np.searchsorted(r_sorted, [start, stop])
        if lo == hi:
            continue
        D = xx[start:stop, None] + xx[None, :] - 2.0 * X[start:stop] @ X.T
        D[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        sel = order[lo:hi]
        target = D[rows[sel] - start, cols[sel]]
        # rank = number of points strictly closer (the self entry is -inf, so it counts as 1)
        out[sel] = np.sum(D[rows[sel] - start] < target[:, None], axis=1)
    return out


def trustworthiness(X, Y, n_neighbors: int = 5) -> float:
    """Venna and Kaski's trustworthiness, as sklearn defines it.

    Penalizes points that are among a point's k nearest in the embedding but
    far away in the input: 1 means no such intruders.
    """
    n = X.shape[0]
    k = n_neighbors
    if k >= n / 2:
        raise ValueError("n_neighbors must be less than n_samples / 2")
    idx_emb, _ = knn(Y, k)
    rows = np.repeat(np.arange(n), k)
    ranks = _ranks_of_neighbors(X, rows, idx_emb.ravel())
    t = np.sum(np.maximum(ranks - k, 0))
    return float(1.0 - t * (2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0))))


def knn_recall(X, Y, k: int = 10) -> float:
    """Fraction of each point's k input-space neighbours kept in the embedding."""
    a, _ = knn(X, k)
    b, _ = knn(Y, k)
    hits = sum(len(np.intersect1d(r, s, assume_unique=True)) for r, s in zip(a, b))
    return hits / (k * X.shape[0])


def knn_accuracy(Y, labels, k: int = 10) -> float:
    """Leave-one-out k-NN classification accuracy in the embedding."""
    labels = np.asarray(labels)
    idx, _ = knn(Y, k)
    classes, inv = np.unique(labels, return_inverse=True)
    votes = np.zeros((len(labels), classes.size))
    np.add.at(votes, (np.repeat(np.arange(len(labels)), k), inv[idx].ravel()), 1)
    return float(np.mean(np.argmax(votes, axis=1) == inv))


def kl_divergence(P, Y, chunk: int = 2048) -> float:
    """Exact KL(P || Q) for an embedding, in O(N^2) time but O(N) memory.

    Works for a dense or sparse P with a = 1. Used to score runs whose own
    reported KL used an approximate Z.
    """
    Y = np.asarray(Y, dtype=np.float64)
    n = Y.shape[0]
    Z = 0.0
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        d2 = np.zeros((stop - start, n))
        for k in range(Y.shape[1]):
            diff = Y[start:stop, k, None] - Y[None, :, k]
            d2 += diff * diff
        W = 1.0 / (1.0 + d2)
        W[np.arange(stop - start), np.arange(start, stop)] = 0.0
        Z += W.sum()
    if isinstance(P, SparseP):
        rows, cols, p = P.rows, P.indices, P.data
    else:
        rows, cols = np.nonzero(~np.eye(n, dtype=bool))
        p = P[rows, cols]
    diff = Y[rows] - Y[cols]
    w = 1.0 / (1.0 + np.einsum("ij,ij->i", diff, diff))
    q = np.maximum(w / Z, MACHINE_EPSILON)
    return float(np.sum(p * np.log(np.maximum(p, MACHINE_EPSILON) / q)))


def cluster_spread(Y, labels) -> dict:
    """Each label's RMS radius around its centroid, in embedding units."""
    labels = np.asarray(labels)
    out = {}
    for c in np.unique(labels):
        pts = Y[labels == c]
        out[c.item() if hasattr(c, "item") else c] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, axis=1))))
    return out
