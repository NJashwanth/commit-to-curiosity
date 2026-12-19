import numpy as np
import pytest

from ttsne import affinity as A


def test_squared_distances_match_direct(rng):
    X = rng.normal(size=(20, 5))
    D = A.squared_distances(X)
    ref = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    assert np.allclose(D, ref, atol=1e-12)
    assert np.all(np.diag(D) == 0)
    Y = rng.normal(size=(7, 5))
    assert np.allclose(A.squared_distances(X, Y), ((X[:, None] - Y[None]) ** 2).sum(-1))


def test_embedding_distances_keep_digits_when_tiny(rng):
    Y = 1e-4 * rng.normal(size=(30, 2))
    ref = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    assert np.allclose(A.embedding_distances(Y), ref, rtol=1e-13, atol=0)


def test_knn_is_exact_and_sorted(rng):
    X = rng.normal(size=(200, 4))
    idx, d2 = A.knn(X, 7, chunk_elems=1000)  # several chunks
    D = A.squared_distances(X)
    np.fill_diagonal(D, np.inf)
    ref = np.argsort(D, axis=1)[:, :7]
    assert np.array_equal(idx, ref)
    assert np.all(np.diff(d2, axis=1) >= 0)
    assert np.allclose(d2, np.take_along_axis(D, ref, 1))
    with pytest.raises(ValueError):
        A.knn(X, 200)


@pytest.mark.parametrize("perp", [2.0, 10.0, 30.0])
def test_each_row_hits_the_perplexity(rng, perp):
    X = rng.normal(size=(120, 6))
    P, beta, steps = A.binary_search_perplexity(A.squared_distances(X), perp)
    assert np.allclose(P.sum(1), 1.0)
    assert np.all(np.diag(P) == 0)
    for i in range(0, 120, 17):
        assert abs(np.log(A.perplexity_of(P[i])) - np.log(perp)) <= 1e-5 + 1e-12
    assert np.all(beta > 0) and np.all(steps >= 1)


def test_search_trace_matches_vectorized(rng):
    X = rng.normal(size=(50, 3))
    D = A.squared_distances(X)
    P, beta, steps = A.binary_search_perplexity(D, 12.0)
    tr = A.search_trace(np.delete(D[3], 3), 12.0)
    assert len(tr) == steps[3]
    assert tr[-1][0] == pytest.approx(beta[3], rel=1e-12)
    assert abs(tr[-1][2] - 12.0) < 1e-3


def test_unconverged_rows_stop_at_step_limit(rng):
    D = A.squared_distances(rng.normal(size=(30, 3)))
    _, _, steps = A.binary_search_perplexity(D, 10.0, n_steps=3)
    assert steps.max() == 3


def test_all_zero_row_uses_epsilon():
    # far apart points with a huge beta underflow every exp to 0
    D = np.array([[0.0, 1e6, 1e6], [1e6, 0.0, 1e6], [1e6, 1e6, 0.0]])
    P, _, _ = A.binary_search_perplexity(D, 1.5, n_steps=1)
    assert np.all(np.isfinite(P))


def test_joint_probabilities_properties(small_X):
    X, _ = small_X
    P = A.joint_probabilities(X, 10.0)
    assert np.allclose(P, P.T)
    assert P.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.diag(P) == 0)
    assert P[~np.eye(90, dtype=bool)].min() >= A.MACHINE_EPSILON
    with pytest.raises(ValueError):
        A.joint_probabilities(X[:10], 30.0)


def test_sparse_p_symmetric_and_normalized(small_X):
    X, _ = small_X
    S = A.joint_probabilities_nn(X, 5.0)
    D = S.to_dense()
    assert np.allclose(D, D.T)
    assert D.sum() == pytest.approx(1.0)
    assert np.all(np.diag(D) == 0)
    assert S.nnz == np.count_nonzero(D)
    assert np.array_equal(S.rows, np.nonzero(D)[0])
    assert np.allclose(S.scaled(12.0).data, 12 * S.data)
    # with every other point as a neighbour, sparse equals dense (bar the eps floor)
    full = A.joint_probabilities_nn(X, 10.0, n_neighbors=89)
    assert np.allclose(full.to_dense(), A.joint_probabilities(X, 10.0), atol=1e-15)


def test_matches_sklearn_exactly():
    sk = pytest.importorskip("sklearn.manifold._t_sne")
    from scipy.spatial.distance import squareform
    from sklearn.datasets import load_digits
    from sklearn.metrics import pairwise_distances
    from sklearn.neighbors import NearestNeighbors

    X = load_digits().data[:400]
    D = pairwise_distances(X, squared=True).astype(np.float32)
    ref = squareform(sk._joint_probabilities(D, 30.0, 0))
    np.fill_diagonal(ref, 0)
    P = A.joint_probabilities(sqdist=D.astype(np.float64), perplexity=30.0)
    assert np.max(np.abs(P - ref) / np.maximum(ref, 1e-300)) < 1e-12

    G = NearestNeighbors(n_neighbors=91).fit(X).kneighbors_graph(mode="distance")
    G.data = (G.data**2).astype(np.float32).astype(np.float64)
    ref_nn = sk._joint_probabilities_nn(G.copy(), 30.0, 0).toarray()
    G.sort_indices()
    S = A.joint_probabilities_nn(perplexity=30.0, neighbors=(G.indices.reshape(400, -1), G.data.reshape(400, -1)))
    assert np.max(np.abs(S.to_dense() - ref_nn)) < 1e-17
