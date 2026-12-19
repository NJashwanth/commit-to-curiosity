"""The t-SNE objective: KL(P || Q) and its gradient.

In the embedding, q_ij = w_ij / Z with the Student-t kernel
w_ij = (1 + |y_i - y_j|^2 / a)^(-(a + 1) / 2) and Z = sum over i != j of w_ij.
The gradient of KL(P || Q) is

    dC/dy_i = (2 (a + 1) / a) * sum_j (p_ij - q_ij) (1 + |y_i - y_j|^2 / a)^-1 (y_i - y_j)

which for a = 1 (plain t-SNE) splits into an attractive part over the sparse P
and a repulsive part over all pairs:

    dC/dy_i = 4 * ( sum_j p_ij w_ij (y_i - y_j)  -  sum_j w_ij^2 (y_i - y_j) / Z )

The attractive part is exact and cheap (it only touches P's nonzeros). The
repulsive part is the O(N^2) one; Barnes-Hut (bh.py) and FFT interpolation
(fft.py) approximate it.
"""

from __future__ import annotations

import numpy as np

from .affinity import MACHINE_EPSILON, SparseP, embedding_distances


def kl_exact(Y: np.ndarray, P: np.ndarray, dof: float = 1.0, compute_error: bool = True):
    """Exact KL and gradient for a dense P, O(N^2) time and memory.

    Returns (kl, grad). kl is NaN when compute_error is False.
    """
    Y = np.asarray(Y, dtype=np.float64)
    d2 = embedding_distances(Y)
    base = 1.0 + d2 / dof  # (1 + d^2 / a)
    if dof == 1.0:
        W = 1.0 / base
    else:
        W = base ** (-(dof + 1.0) / 2.0)
    np.fill_diagonal(W, 0.0)
    Z = W.sum()
    Q = np.maximum(W / Z, MACHINE_EPSILON)
    np.fill_diagonal(Q, 0.0)
    if compute_error:
        off = ~np.eye(len(Y), dtype=bool)
        kl = float(np.sum(P[off] * np.log(np.maximum(P[off], MACHINE_EPSILON) / Q[off])))
    else:
        kl = float("nan")
    inv = 1.0 / base
    np.fill_diagonal(inv, 0.0)
    M = (P - Q) * inv
    c = 2.0 * (dof + 1.0) / dof
    grad = c * (M.sum(axis=1)[:, None] * Y - M @ Y)
    return kl, grad


def kl_exact_sklearn_style(Y, P, dof: float = 1.0):
    """sklearn's exact gradient formula, kept to show where it goes wrong.

    sklearn multiplies (p - q) by the kernel w itself rather than by
    (1 + d^2 / a)^-1. The two agree only when a = 1, so for a 3-D embedding,
    where sklearn sets a = 2, its exact gradient is not the gradient of its
    own objective.
    """
    Y = np.asarray(Y, dtype=np.float64)
    d2 = embedding_distances(Y)
    W = (1.0 + d2 / dof) ** (-(dof + 1.0) / 2.0)
    np.fill_diagonal(W, 0.0)
    Q = np.maximum(W / W.sum(), MACHINE_EPSILON)
    np.fill_diagonal(Q, 0.0)
    M = (P - Q) * W
    c = 2.0 * (dof + 1.0) / dof
    return c * (M.sum(axis=1)[:, None] * Y - M @ Y)


def attractive(Y: np.ndarray, P: SparseP):
    """Attractive forces sum_j p_ij w_ij (y_i - y_j) and sum p_ij log w_ij.

    Returns (F (n, d), sum_p_log_w).
    """
    # np.take is several times faster than fancy indexing for this gather
    diff = np.take(Y, P.rows, axis=0) - np.take(Y, P.indices, axis=0)
    d2 = np.einsum("ij,ij->i", diff, diff)
    w = 1.0 / (1.0 + d2)
    diff *= (P.data * w)[:, None]
    F = np.zeros_like(Y)
    nonempty = np.diff(P.indptr) > 0
    # rows are contiguous in CSR order, so one reduceat sums each row's forces
    F[nonempty] = np.add.reduceat(diff, P.indptr[:-1][nonempty], axis=0)
    return F, float(np.dot(P.data, np.log(w)))


def repulsive_exact(Y: np.ndarray):
    """Exact repulsion: (sum_j w_ij^2 (y_i - y_j), Z) for a = 1."""
    d2 = embedding_distances(Y)
    W = 1.0 / (1.0 + d2)
    np.fill_diagonal(W, 0.0)
    W2 = W * W
    F = W2.sum(axis=1)[:, None] * Y - W2 @ Y
    return F, float(W.sum())


def combine(Y, P: SparseP, rep_F, Z, compute_error=True):
    """Assemble KL and gradient from the attractive pass and a repulsion."""
    F_attr, sum_plogw = attractive(Y, P)
    grad = 4.0 * (F_attr - rep_F / Z)
    if compute_error:
        p = P.data
        psum = p.sum()
        # KL = sum p log p - sum p log w + (sum p) log Z, with q floored like sklearn.
        kl = float(np.sum(p * np.log(np.maximum(p, MACHINE_EPSILON))) - sum_plogw + psum * np.log(Z))
    else:
        kl = float("nan")
    return kl, grad


def kl_sparse_exact(Y, P: SparseP, compute_error=True):
    """Sparse P with exact O(N^2) repulsion: the reference for BH and FFT."""
    Y = np.asarray(Y, dtype=np.float64)
    F, Z = repulsive_exact(Y)
    return combine(Y, P, F, Z, compute_error)
