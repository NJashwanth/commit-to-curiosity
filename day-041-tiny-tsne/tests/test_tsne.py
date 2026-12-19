import numpy as np
import pytest

from ttsne import affinity as A
from ttsne.gradient import (
    attractive,
    combine,
    kl_exact,
    kl_exact_sklearn_style,
    kl_sparse_exact,
    repulsive_exact,
)
from ttsne.tsne import TSNE, pca_init


def _fd(f, Y, h=1e-6):
    g = np.zeros_like(Y)
    for idx in np.ndindex(Y.shape):
        a = Y.copy()
        a[idx] += h
        b = Y.copy()
        b[idx] -= h
        g[idx] = (f(a) - f(b)) / (2 * h)
    return g


@pytest.mark.parametrize("dof,dim", [(1.0, 2), (2.0, 3), (0.5, 2)])
def test_exact_gradient_matches_finite_differences(rng, small_X, dof, dim):
    X, _ = small_X
    P = A.joint_probabilities(X[:25], 5.0)
    Y = rng.normal(size=(25, dim))
    kl, g = kl_exact(Y, P, dof)
    fd = _fd(lambda Z: kl_exact(Z, P, dof)[0], Y)
    assert np.max(np.abs(g - fd)) < 1e-7 * max(1.0, np.abs(fd).max())
    assert np.isnan(kl_exact(Y, P, dof, compute_error=False)[0])


def test_sklearn_style_gradient_is_wrong_off_dof_one(rng, small_X):
    X, _ = small_X
    P = A.joint_probabilities(X[:25], 5.0)
    Y = rng.normal(size=(25, 3))
    assert np.allclose(kl_exact_sklearn_style(Y, P, 1.0), kl_exact(Y, P, 1.0)[1])
    bad = kl_exact_sklearn_style(Y, P, 2.0)
    good = kl_exact(Y, P, 2.0)[1]
    assert np.max(np.abs(bad - good)) > 0.1 * np.abs(good).max()


def test_sparse_objective_matches_dense(rng, small_X):
    X, _ = small_X
    S = A.joint_probabilities_nn(X, 10.0, n_neighbors=89)
    Y = rng.normal(size=(90, 2)) * 3
    kl_s, g_s = kl_sparse_exact(Y, S)
    kl_d, g_d = kl_exact(Y, A.joint_probabilities(X, 10.0))
    assert kl_s == pytest.approx(kl_d, rel=1e-9)
    assert np.allclose(g_s, g_d, atol=1e-12)
    F, Z = repulsive_exact(Y)
    assert np.isnan(combine(Y, S, F, Z, compute_error=False)[0])


def test_attractive_handles_empty_rows(rng):
    S = A.symmetrize(np.array([0]), np.array([2]), np.array([1.0]), 4)
    F, _ = attractive(rng.normal(size=(4, 2)), S)
    assert np.all(F[1] == 0) and np.all(F[3] == 0)
    assert np.allclose(F[0], -F[2])


def test_pca_init_matches_sklearn(small_X):
    PCA = pytest.importorskip("sklearn.decomposition").PCA
    X, _ = small_X
    S = PCA(2).fit_transform(X)
    S = S / np.std(S[:, 0]) * 1e-4
    assert np.allclose(pca_init(X), S, atol=1e-15)
    with pytest.raises(ValueError):
        pca_init(np.ones((10, 3)))


def test_separates_clusters(small_X):
    X, y = small_X
    r = TSNE(method="exact", perplexity=10, max_iter=400).fit(X)
    Y = r.embedding
    c = np.array([Y[y == k].mean(0) for k in range(3)])
    within = max(np.abs(Y[y == k] - c[k]).max() for k in range(3))
    between = min(np.linalg.norm(c[a] - c[b]) for a in range(3) for b in range(a + 1, 3))
    assert between > 2 * within
    assert r.n_iter == 399
    assert [s.iteration for s in r.history] == list(range(50, 401, 50))
    assert r.kl < r.history[5].kl + 1e-12


@pytest.mark.parametrize("method", ["sparse-exact", "bh", "fft"])
def test_methods_agree_on_quality(small_X, method):
    X, y = small_X
    r = TSNE(method=method, perplexity=10, max_iter=350, init="random", random_state=3).fit(X)
    from ttsne.metrics import knn_accuracy

    assert knn_accuracy(r.embedding, y, 5) == 1.0


def test_options_and_errors(small_X):
    X, _ = small_X
    with pytest.raises(ValueError):
        TSNE(method="nope")
    with pytest.raises(ValueError):
        TSNE(method="bh", dof=2.0)
    with pytest.raises(ValueError):
        TSNE(method="fft", n_components=3)
    with pytest.raises(ValueError):
        TSNE(init="zeros").fit(X)
    with pytest.raises(ValueError):
        TSNE(init=np.zeros((5, 2))).fit(X)
    calls = []
    r = TSNE(method="exact", perplexity=10, max_iter=300, learning_rate=100.0, record_every=100,
             callback=lambda i, Y, e: calls.append(i), verbose=True, n_components=3, dof=2.0).fit(X)
    assert calls == [50, 100, 150, 200, 250, 300]
    assert [f[0] for f in r.frames] == [0, 100, 200, 300]
    assert r.embedding.shape == (90, 3)
    Y = TSNE(method="exact", perplexity=10, max_iter=250).fit_transform(X)
    assert Y.shape == (90, 2)


def test_stops_on_small_gradient(small_X):
    X, _ = small_X
    r = TSNE(method="exact", perplexity=10, max_iter=1000, min_grad_norm=1e3).fit(X)
    assert r.n_iter < 300


def test_stops_without_progress(small_X):
    class Flat(TSNE):
        def objective(self, Y, P, compute_error):
            return 1.0, np.ones_like(Y)

    X, _ = small_X
    r = Flat(method="exact", perplexity=10, max_iter=2000, n_iter_without_progress=100).fit(X)
    # first check at 300 sets the best; no progress after it, so it stops at the check after 400
    assert r.n_iter == 449


def test_precomputed_p_with_array_init(small_X):
    X, _ = small_X
    P = A.joint_probabilities_nn(X, 10.0)
    Y0 = pca_init(X)
    a = TSNE(method="sparse-exact", perplexity=10, max_iter=260, init=Y0).fit(P=P)
    b = TSNE(method="sparse-exact", perplexity=10, max_iter=260, init=Y0).fit(X)
    assert np.allclose(a.embedding, b.embedding)


def test_lockstep_with_sklearn_before_chaos():
    """Same P, same start: sklearn's optimizer and ours agree to 1e-10 for 60 steps."""
    sk = pytest.importorskip("sklearn.manifold._t_sne")
    from scipy.spatial.distance import squareform
    from sklearn.datasets import load_digits
    from sklearn.metrics import pairwise_distances

    X = load_digits().data[:300]
    n = 300
    Y0 = pca_init(X)
    Pc = sk._joint_probabilities(pairwise_distances(X, squared=True), 30.0, 0)
    P = squareform(Pc)
    np.fill_diagonal(P, 0)
    e1, g1 = sk._kl_divergence(Y0.ravel(), Pc * 12, 1, n, 2)
    e2, g2 = kl_exact(Y0, P * 12)
    assert e1 == pytest.approx(e2, rel=1e-13)
    assert np.allclose(g1, g2.ravel(), rtol=1e-12, atol=0)
    p, _, _ = sk._gradient_descent(sk._kl_divergence, Y0.ravel().copy(), it=0, max_iter=60, n_iter_check=50,
                                   n_iter_without_progress=250, momentum=0.5, learning_rate=50.0, min_gain=0.01,
                                   min_grad_norm=1e-7, args=[Pc * 12, 1, n, 2])
    r = TSNE(method="exact", init=Y0.copy(), max_iter=60, exploration_iter=60).fit(P=P)
    assert np.abs(p.reshape(n, 2) - r.embedding).max() / np.abs(r.embedding).max() < 1e-9
