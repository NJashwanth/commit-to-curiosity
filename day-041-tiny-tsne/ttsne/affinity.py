"""Input-space affinities: the perplexity search and the joint probabilities P.

t-SNE turns distances in the input space into probabilities. Point i picks
neighbour j with probability p(j|i) proportional to exp(-beta_i * d_ij^2),
where beta_i (one over twice the Gaussian variance) is tuned per point so the
conditional distribution has a chosen perplexity, 2^entropy, which reads as an
effective number of neighbours. The joint P is the symmetrized
(p(j|i) + p(i|j)) / 2N.

The search is the same bisection sklearn and the original C++ use (start at
beta = 1, double or halve until bracketed, then halve the bracket, stop when
the entropy is within 1e-5 nats), but vectorized: every row moves one step per
NumPy pass, and rows drop out as they converge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MACHINE_EPSILON = np.finfo(np.float64).eps
EPSILON_DBL = 1e-8  # what sklearn substitutes for an all-zero row sum
PERPLEXITY_TOLERANCE = 1e-5


def squared_distances(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at zero."""
    X = np.asarray(X, dtype=np.float64)
    same = Y is None
    Y = X if same else np.asarray(Y, dtype=np.float64)
    xx = np.einsum("ij,ij->i", X, X)
    yy = xx if same else np.einsum("ij,ij->i", Y, Y)
    D = xx[:, None] + yy[None, :] - 2.0 * (X @ Y.T)
    np.maximum(D, 0.0, out=D)
    if same:
        np.fill_diagonal(D, 0.0)
    return D


def embedding_distances(Y: np.ndarray) -> np.ndarray:
    """Squared distances in a low-dimensional embedding, by direct differences.

    The |x|^2 + |y|^2 - 2xy shortcut loses about half the digits when points
    are tiny and close together, as they are at the start of t-SNE (std 1e-4),
    so the embedding uses (y_i - y_j)^2 summed per axis instead.
    """
    Y = np.asarray(Y, dtype=np.float64)
    D = np.zeros((Y.shape[0], Y.shape[0]))
    for k in range(Y.shape[1]):
        diff = Y[:, k, None] - Y[None, :, k]
        D += diff * diff
    return D


def knn(X: np.ndarray, k: int, chunk_elems: int = 20_000_000):
    """Exact k nearest neighbours by brute force in row chunks.

    Returns (indices, squared distances), each (n, k), nearest first, with the
    point itself excluded.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be in [1, {n - 1}], got {k}")
    rows = max(1, chunk_elems // n)
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    xx = np.einsum("ij,ij->i", X, X)
    for start in range(0, n, rows):
        stop = min(n, start + rows)
        D = xx[start:stop, None] + xx[None, :] - 2.0 * (X[start:stop] @ X.T)
        np.maximum(D, 0.0, out=D)
        r = np.arange(stop - start)
        D[r, r + start] = np.inf
        part = np.argpartition(D, k - 1, axis=1)[:, :k]
        pd = np.take_along_axis(D, part, axis=1)
        order = np.argsort(pd, axis=1, kind="stable")
        idx[start:stop] = np.take_along_axis(part, order, axis=1)
        dist[start:stop] = np.take_along_axis(pd, order, axis=1)
    return idx, dist


def binary_search_perplexity(
    sqdist: np.ndarray,
    perplexity: float,
    tol: float = PERPLEXITY_TOLERANCE,
    n_steps: int = 100,
    exclude_self: bool | None = None,
):
    """Find each row's beta so the conditional distribution has the perplexity.

    `sqdist` is (n, k): a full square matrix (k == n, the diagonal is skipped)
    or each point's k neighbours. Returns (P_cond, beta, steps), where steps
    is how many bisection steps each row took.
    """
    sqdist = np.asarray(sqdist, dtype=np.float64)
    n, k = sqdist.shape
    if exclude_self is None:
        exclude_self = k == n
    desired = np.log(perplexity)
    beta = np.ones(n)
    beta_min = np.full(n, -np.inf)
    beta_max = np.full(n, np.inf)
    P = np.zeros((n, k))
    steps = np.zeros(n, dtype=np.int64)
    active = np.arange(n)
    for _ in range(n_steps):
        if active.size == 0:
            break
        D = sqdist[active]
        b = beta[active]
        Pi = np.exp(-D * b[:, None])
        if exclude_self:
            Pi[np.arange(active.size), active] = 0.0
        s = Pi.sum(axis=1)
        s[s == 0.0] = EPSILON_DBL
        Pi /= s[:, None]
        H = np.log(s) + b * np.einsum("ij,ij->i", D, Pi)
        diff = H - desired
        P[active] = Pi
        steps[active] += 1
        done = np.abs(diff) <= tol
        go = ~done
        up = go & (diff > 0.0)
        down = go & (diff <= 0.0)
        a_up, a_dn = active[up], active[down]
        beta_min[a_up] = beta[a_up]
        bm = beta_max[a_up]
        beta[a_up] = np.where(np.isinf(bm), beta[a_up] * 2.0, (beta[a_up] + bm) / 2.0)
        beta_max[a_dn] = beta[a_dn]
        bn = beta_min[a_dn]
        beta[a_dn] = np.where(np.isinf(bn), beta[a_dn] / 2.0, (beta[a_dn] + bn) / 2.0)
        active = active[go]
    return P, beta, steps


def perplexity_of(P_row: np.ndarray) -> float:
    """2^H of one probability row (natural log entropy, so exp(H))."""
    p = P_row[P_row > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def joint_probabilities(X=None, perplexity: float = 30.0, sqdist=None) -> np.ndarray:
    """Dense symmetric P (n, n) with a zero diagonal, summing to 1.

    Off-diagonal entries are floored at machine epsilon, as sklearn does.
    """
    if sqdist is None:
        sqdist = squared_distances(X)
    n = sqdist.shape[0]
    if perplexity >= n:
        raise ValueError(f"perplexity ({perplexity}) must be less than n_samples ({n})")
    cond, _, _ = binary_search_perplexity(sqdist, perplexity)
    P = cond + cond.T
    P /= max(P.sum(), MACHINE_EPSILON)
    np.maximum(P, MACHINE_EPSILON, out=P)
    np.fill_diagonal(P, 0.0)
    return P


@dataclass
class SparseP:
    """A symmetric sparse P in CSR form: row i's entries are
    data[indptr[i]:indptr[i+1]] at columns indices[...]."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    n: int

    def __post_init__(self):
        self._rows = None

    @property
    def rows(self) -> np.ndarray:
        if self._rows is None:
            self._rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        return self._rows

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def to_dense(self) -> np.ndarray:
        D = np.zeros((self.n, self.n))
        D[self.rows, self.indices] = self.data
        return D

    def scaled(self, factor: float) -> "SparseP":
        out = SparseP(self.indptr, self.indices, self.data * factor, self.n)
        out._rows = self._rows
        return out


def symmetrize(rows, cols, vals, n: int) -> SparseP:
    """P + P^T normalized to sum 1, as a CSR matrix with sorted columns."""
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    v = np.concatenate([vals, vals])
    keys = r.astype(np.int64) * n + c
    uniq, inv = np.unique(keys, return_inverse=True)
    data = np.bincount(inv, weights=v)
    data /= max(data.sum(), MACHINE_EPSILON)
    ur = uniq // n
    indptr = np.searchsorted(ur, np.arange(n + 1)).astype(np.int64)
    return SparseP(indptr, (uniq % n).astype(np.int64), data, n)


def joint_probabilities_nn(
    X=None, perplexity: float = 30.0, n_neighbors: int | None = None, neighbors=None
) -> SparseP:
    """Sparse P from each point's k = 3 * perplexity nearest neighbours.

    `neighbors` may be passed as (indices, squared distances) to skip the search.
    """
    if neighbors is None:
        n = X.shape[0]
        k = n_neighbors or min(n - 1, int(3.0 * perplexity + 1))
        neighbors = knn(X, k)
    idx, d2 = neighbors
    n, k = idx.shape
    cond, _, _ = binary_search_perplexity(d2, perplexity, exclude_self=False)
    return symmetrize(np.repeat(np.arange(n), k), idx.ravel(), cond.ravel(), n)


def search_trace(sqdist_row: np.ndarray, perplexity: float, tol: float = PERPLEXITY_TOLERANCE, n_steps: int = 100):
    """The bisection for one point, step by step: a list of (beta, entropy, perplexity).

    `sqdist_row` holds the squared distances to the other points (self excluded).
    """
    d = np.asarray(sqdist_row, dtype=np.float64)
    desired = np.log(perplexity)
    beta, lo, hi = 1.0, -np.inf, np.inf
    out = []
    for _ in range(n_steps):
        p = np.exp(-d * beta)
        s = p.sum() or EPSILON_DBL
        p /= s
        H = float(np.log(s) + beta * np.dot(d, p))
        out.append((beta, H, float(np.exp(H))))
        diff = H - desired
        if abs(diff) <= tol:
            break
        if diff > 0:
            lo = beta
            beta = beta * 2.0 if np.isinf(hi) else (beta + hi) / 2.0
        else:
            hi = beta
            beta = beta / 2.0 if np.isinf(lo) else (beta + lo) / 2.0
    return out
