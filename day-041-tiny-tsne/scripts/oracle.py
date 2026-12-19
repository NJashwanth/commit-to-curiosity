"""Check tiny-tsne against scikit-learn and openTSNE on the digits.

    pip install scikit-learn openTSNE
    python scripts/oracle.py [--quick]

1. P: our perplexity search and joint P against sklearn's, from the same distances.
2. Gradient: our exact KL and gradient against sklearn's, and both against
   finite differences, including a 3-D embedding (sklearn's a = 2).
3. Optimizer: the same P and start through sklearn's _gradient_descent and
   ours, compared every few iterations until floating-point chaos separates them.
4. Full runs: final exact KL, trustworthiness, 10-NN accuracy and time for each
   of our methods next to sklearn exact, sklearn Barnes-Hut and openTSNE (FFT).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.spatial.distance import squareform
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE as SKTSNE
from sklearn.manifold import _t_sne as sk
from sklearn.manifold import trustworthiness as sk_trust
from sklearn.metrics import pairwise_distances

from ttsne import affinity as A
from ttsne import metrics
from ttsne.gradient import kl_exact
from ttsne.tsne import TSNE, pca_init


def fd_grad(f, y, h=1e-6):
    g = np.zeros_like(y)
    for i in range(y.size):
        a, b = y.copy(), y.copy()
        a[i] += h
        b[i] -= h
        g[i] = (f(a) - f(b)) / (2 * h)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the slow exact full runs")
    args = ap.parse_args()
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64)
    n = X.shape[0]

    print("== 1. affinities, from sklearn's float32 squared distances ==")
    D = pairwise_distances(X, squared=True).astype(np.float32)
    ref = squareform(sk._joint_probabilities(D, 30.0, 0))
    np.fill_diagonal(ref, 0)
    P = A.joint_probabilities(sqdist=D.astype(np.float64), perplexity=30.0)
    off = ref > 0
    print(f"dense P, all {n} points: max relative difference {np.max(np.abs(P[off] - ref[off]) / ref[off]):.2e}")

    print("\n== 2. gradient ==")
    rng = np.random.default_rng(0)
    m = 40
    Pc = sk._joint_probabilities(pairwise_distances(X[:m], squared=True), 10.0, 0)
    Pm = squareform(Pc)
    for dim in (2, 3):
        dof = max(dim - 1, 1)
        Y = rng.normal(size=(m, dim))
        e_sk, g_sk = sk._kl_divergence(Y.ravel(), Pc, dof, m, dim)
        e_me, g_me = kl_exact(Y, Pm, dof)
        fd = fd_grad(lambda v: sk._kl_divergence(v, Pc, dof, m, dim)[0], Y.ravel())
        scale = np.abs(fd).max()
        print(f"{dim}-D (a = {dof}): KL ours {e_me:.10f} sklearn {e_sk:.10f}; "
              f"max gradient error vs finite differences: ours {np.abs(g_me.ravel() - fd).max() / scale:.1e}, "
              f"sklearn {np.abs(g_sk - fd).max() / scale:.1e}")

    print("\n== 3. optimizer in lockstep (300 digits, same P and start) ==")
    k = 300
    Y0 = pca_init(X[:k])
    Pc = sk._joint_probabilities(pairwise_distances(X[:k], squared=True), 30.0, 0)
    Pk = squareform(Pc)
    np.fill_diagonal(Pk, 0)
    print(f"{'iteration':>10} {'max |dY| / max |Y|':>20}")
    for it in (1, 10, 25, 50, 75, 100, 125, 150, 200, 250):
        p, _, _ = sk._gradient_descent(sk._kl_divergence, Y0.ravel().copy(), it=0, max_iter=it, n_iter_check=50,
                                       n_iter_without_progress=250, momentum=0.5, learning_rate=50.0,
                                       min_gain=0.01, min_grad_norm=1e-7, args=[Pc * 12.0, 1, k, 2])
        r = TSNE(method="exact", init=Y0.copy(), max_iter=it, exploration_iter=it).fit(P=Pk)
        d = np.abs(p.reshape(k, 2) - r.embedding).max() / np.abs(r.embedding).max()
        print(f"{it:>10} {d:>20.2e}")

    print("\n== 4. full runs on all 1,797 digits (perplexity 30, 1,000 iterations, PCA start) ==")
    Pnn = A.joint_probabilities_nn(X, 30.0)
    Pdense = A.joint_probabilities(X, 30.0)
    rows = []

    def score(name, Y, secs, Pscore):
        rows.append((name, metrics.kl_divergence(Pscore, Y), sk_trust(X, Y, n_neighbors=12),
                     metrics.knn_accuracy(Y, y), secs))

    runs = [("ttsne fft (p=3)", dict(method="fft")), ("ttsne fft (p=5)", dict(method="fft", n_interp=5)),
            ("ttsne bh (theta=0.5)", dict(method="bh")), ("ttsne sparse-exact", dict(method="sparse-exact"))]
    if not args.quick:
        runs.append(("ttsne exact", dict(method="exact")))
    for name, kw in runs:
        t = time.perf_counter()
        r = TSNE(**kw).fit(X)
        score(name, r.embedding, time.perf_counter() - t, Pdense if kw["method"] == "exact" else Pnn)

    for method in (["barnes_hut"] if args.quick else ["barnes_hut", "exact"]):
        t = time.perf_counter()
        Y = SKTSNE(method=method, init="pca", random_state=0, perplexity=30).fit_transform(X)
        score(f"sklearn {method}", Y, time.perf_counter() - t, Pdense if method == "exact" else Pnn)
    try:
        from openTSNE import TSNE as OT

        for threads in (1, -1):
            t = time.perf_counter()
            Y = np.asarray(OT(perplexity=30, n_jobs=threads, random_state=0).fit(X))
            score(f"openTSNE fft ({'1 thread' if threads == 1 else 'all threads'})", Y, time.perf_counter() - t, Pnn)
    except ImportError:  # pragma: no cover
        print("openTSNE not installed; skipping")
    print(f"{'run':<28} {'exact KL':>9} {'trust k=12':>10} {'10-NN acc':>9} {'seconds':>8}")
    for name, kl, tr, acc, secs in rows:
        print(f"{name:<28} {kl:>9.4f} {tr:>10.4f} {acc:>9.4f} {secs:>8.1f}")
    print("(exact runs are scored on the dense P, the rest on the 90-neighbour sparse P)")


if __name__ == "__main__":
    main()
