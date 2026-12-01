import numpy as np
import pytest

import datasets


def test_moons_shape_labels_and_seed():
    X, y = datasets.make_moons(101, seed=3)
    assert X.shape == (101, 2)
    assert set(np.unique(y)) == {0, 1}
    assert np.sum(y == 1) == 51
    X2, y2 = datasets.make_moons(101, seed=3)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)
    X3, _ = datasets.make_moons(101, seed=4)
    assert not np.allclose(X, X3)


def test_moons_without_noise_lie_on_arcs():
    X, y = datasets.make_moons(200, noise=0.0, seed=0)
    outer = X[y == 0]
    np.testing.assert_allclose(np.hypot(outer[:, 0], outer[:, 1]), 1.0)


def test_circles_radii():
    X, y = datasets.make_circles(200, noise=0.0, factor=0.3, seed=1)
    radius = np.hypot(X[:, 0], X[:, 1])
    np.testing.assert_allclose(radius[y == 0], 1.0)
    np.testing.assert_allclose(radius[y == 1], 0.3)


def test_circles_rejects_bad_factor():
    with pytest.raises(ValueError):
        datasets.make_circles(10, factor=1.5)


def test_friedman_formula_without_noise():
    X, y = datasets.make_friedman1(50, n_features=7, noise=0.0, seed=2)
    assert X.shape == (50, 7)
    expected = (
        10 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20 * (X[:, 2] - 0.5) ** 2
        + 10 * X[:, 3]
        + 5 * X[:, 4]
    )
    np.testing.assert_allclose(y, expected)


def test_friedman_needs_five_features():
    with pytest.raises(ValueError):
        datasets.make_friedman1(10, n_features=4)


@pytest.mark.parametrize(
    "name,task,n_features",
    [
        ("moons", "classification", 2),
        ("circles", "classification", 2),
        ("friedman", "regression", 10),
        ("breast_cancer", "classification", 30),
        ("diabetes", "regression", 10),
    ],
)
def test_load_by_name(name, task, n_features):
    X, y, got_task, names = datasets.load(name, seed=0)
    assert got_task == task
    assert X.shape[1] == n_features == len(names)
    assert len(X) == len(y)


def test_load_respects_n_samples():
    X, _, _, _ = datasets.load("friedman", n_samples=123)
    assert len(X) == 123


def test_load_unknown():
    with pytest.raises(ValueError, match="unknown dataset"):
        datasets.load("iris")
