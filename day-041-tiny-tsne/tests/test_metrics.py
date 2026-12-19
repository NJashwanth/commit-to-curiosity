import numpy as np
import pytest

from ttsne import affinity as A
from ttsne import datasets, metrics
from ttsne.gradient import kl_exact, kl_sparse_exact


def test_trustworthiness_matches_sklearn(rng):
    T = pytest.importorskip("sklearn.manifold").trustworthiness
    X = rng.normal(size=(500, 10))
    Y = X[:, :2] + 0.5 * rng.normal(size=(500, 2))
    for k in (5, 12):
        assert metrics.trustworthiness(X, Y, k) == pytest.approx(T(X, Y, n_neighbors=k), abs=1e-12)
    assert metrics.trustworthiness(X, X, 5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        metrics.trustworthiness(X[:8], Y[:8], 5)


def test_knn_recall_and_accuracy(small_X, rng):
    X, y = small_X
    assert metrics.knn_recall(X, X, 5) == 1.0
    assert metrics.knn_recall(X, rng.normal(size=(90, 2)), 5) < 0.3
    assert metrics.knn_accuracy(X, y, 5) == 1.0
    assert metrics.knn_accuracy(rng.normal(size=(90, 2)), y, 5) < 0.7


def test_kl_divergence_matches_objective(small_X, rng):
    X, _ = small_X
    Y = rng.normal(size=(90, 2)) * 4
    P = A.joint_probabilities(X, 10.0)
    assert metrics.kl_divergence(P, Y, chunk=17) == pytest.approx(kl_exact(Y, P)[0], rel=1e-12)
    S = A.joint_probabilities_nn(X, 10.0)
    assert metrics.kl_divergence(S, Y) == pytest.approx(kl_sparse_exact(Y, S)[0], rel=1e-12)


def test_cluster_spread():
    Y = np.array([[0.0, 0], [2, 0], [10, 10], [10, 14]])
    s = metrics.cluster_spread(Y, np.array([0, 0, 1, 1]))
    assert s == {0: pytest.approx(1.0), 1: pytest.approx(2.0)}


@pytest.mark.parametrize("name", list(datasets.SYNTHETIC))
def test_synthetic_sets(name):
    X, y = datasets.load(name, n=300)
    assert X.shape[0] == len(y) == 300 or name == "distances"
    assert np.isfinite(X).all()
    X2, _ = datasets.load(name, n=300)
    assert np.array_equal(X, X2)


def test_digits_and_files(tmp_path):
    pytest.importorskip("sklearn")
    X, y = datasets.load("digits", n=100)
    assert X.shape == (100, 64) and y.shape == (100,)
    np.save(tmp_path / "a.npy", X)
    np.savetxt(tmp_path / "a.csv", X[:5], delimiter=",")
    np.savetxt(tmp_path / "a.txt", X[:5])
    assert datasets.load(str(tmp_path / "a.npy"))[0].shape == (100, 64)
    assert datasets.load(str(tmp_path / "a.csv"))[0].shape == (5, 64)
    assert datasets.load(str(tmp_path / "a.txt"))[1] is None
    assert datasets.load("digits")[0].shape == (1797, 64)
    with pytest.raises(ValueError):
        datasets.load("nope")


def test_sizes_and_distances_are_what_they_say():
    X, y = datasets.sizes(n=400)
    s = metrics.cluster_spread(X, y)
    assert 8 < s[1] / s[0] < 12
    X, y = datasets.distances(n=300)
    c = np.array([X[y == k].mean(0) for k in range(3)])
    assert 9 < np.linalg.norm(c[0] - c[1]) < 11 and 99 < np.linalg.norm(c[0] - c[2]) < 101
