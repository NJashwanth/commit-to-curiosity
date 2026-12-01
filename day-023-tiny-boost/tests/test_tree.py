import numpy as np
import pytest

import datasets
from tree import LEAF, DecisionTree, resolve_max_features


def test_hand_checked_classification_split():
    # gini at the root is 0.5; x <= 2.5 leaves two pure children
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTree("classification").fit(X, y)
    assert tree.node_count == 3
    assert tree.feature[0] == 0
    assert tree.threshold[0] == 2.5
    assert tree.impurity[0] == pytest.approx(0.5)
    np.testing.assert_array_equal(tree.value[tree.left[0]], [1.0, 0.0])
    np.testing.assert_array_equal(tree.value[tree.right[0]], [0.0, 1.0])


def test_hand_checked_split_picks_the_informative_feature():
    # feature 0 is noise; feature 1 separates the classes after the 3rd sample
    X = np.array([[5, 1], [1, 2], [4, 3], [2, 10], [3, 11], [6, 12]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    split = DecisionTree("classification", max_depth=1).fit(X, y)
    assert (split.feature[0], split.threshold[0]) == (1, 6.5)


def test_hand_checked_regression_split():
    # left mean 1, right mean 10: mse drops from 20.25 to 0
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 10.0, 10.0])
    tree = DecisionTree("regression").fit(X, y)
    assert tree.threshold[0] == 1.5
    assert tree.impurity[0] == pytest.approx(20.25)
    np.testing.assert_allclose(tree.predict([[0.2], [2.7]]), [1.0, 10.0])


def test_entropy_split_value():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 1, 1, 1])
    tree = DecisionTree("classification", criterion="entropy").fit(X, y)
    p = 0.25
    assert tree.impurity[0] == pytest.approx(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
    assert tree.threshold[0] == 0.5


def test_pure_node_becomes_leaf():
    X = np.arange(10, dtype=float)[:, None]
    tree = DecisionTree("classification").fit(X, np.ones(10, dtype=int))
    assert tree.node_count == 1 and tree.feature[0] == LEAF
    np.testing.assert_array_equal(tree.predict(X), np.ones(10))
    reg = DecisionTree("regression").fit(X, np.full(10, 3.5))
    assert reg.node_count == 1


def test_constant_features_cannot_split():
    X = np.ones((6, 2))
    tree = DecisionTree("classification").fit(X, np.array([0, 1, 0, 1, 0, 1]))
    assert tree.node_count == 1
    np.testing.assert_allclose(tree.predict_proba(X), 0.5)


def test_max_depth_limit():
    X, y = datasets.make_moons(300, seed=1)
    for depth in (1, 2, 4):
        tree = DecisionTree("classification", max_depth=depth).fit(X, y)
        assert tree.depth == depth
        assert tree.n_leaves <= 2**depth


def test_min_samples_leaf_limit():
    X, y = datasets.make_friedman1(300, seed=2)
    tree = DecisionTree("regression", min_samples_leaf=17).fit(X, y)
    leaves = tree.feature == LEAF
    assert tree.n_samples[leaves].min() >= 17
    counts = np.bincount(tree.apply(X), minlength=tree.node_count)
    np.testing.assert_array_equal(counts[leaves], tree.n_samples[leaves])


def test_min_samples_split_limit():
    X, y = datasets.make_moons(200, seed=1)
    tree = DecisionTree("classification", min_samples_split=50).fit(X, y)
    internal = tree.feature != LEAF
    assert tree.n_samples[internal].min() >= 50


def test_min_impurity_decrease_prunes():
    X, y = datasets.make_moons(300, seed=1)
    full = DecisionTree("classification").fit(X, y)
    pruned = DecisionTree("classification", min_impurity_decrease=0.01).fit(X, y)
    assert pruned.node_count < full.node_count
    assert DecisionTree("classification", min_impurity_decrease=1.0).fit(X, y).node_count == 1


def test_perfect_fit_on_separable_data():
    X, y = datasets.make_circles(300, noise=0.0, factor=0.5, seed=3)
    tree = DecisionTree("classification").fit(X, y)
    assert np.mean(tree.predict(X) == y) == 1.0


def test_unpruned_regression_tree_interpolates_training_data():
    X, y = datasets.make_friedman1(200, seed=4)
    tree = DecisionTree("regression").fit(X, y)
    np.testing.assert_allclose(tree.predict(X), y)


def test_string_labels_and_probabilities():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array(["cat", "cat", "dog", "dog", "eel", "eel"])
    tree = DecisionTree("classification").fit(X, y)
    np.testing.assert_array_equal(tree.classes_, ["cat", "dog", "eel"])
    np.testing.assert_array_equal(tree.predict(X), y)
    np.testing.assert_allclose(tree.predict_proba(X).sum(axis=1), 1.0)


def test_fixed_classes_keeps_missing_class_column():
    X = np.array([[0.0], [1.0]])
    tree = DecisionTree("classification").fit(X, np.array([0, 2]), classes=np.array([0, 1, 2]))
    assert tree.predict_proba(X).shape == (2, 3)
    with pytest.raises(ValueError, match="outside"):
        DecisionTree("classification").fit(X, np.array([0, 5]), classes=np.array([0, 1]))


def test_feature_importances_point_at_signal():
    X, y = datasets.make_friedman1(500, seed=0)
    imp = DecisionTree("regression", max_depth=6).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert imp[:5].sum() > 0.9
    raw = DecisionTree("regression", max_depth=6).fit(X, y).feature_importances(normalize=False)
    assert raw.sum() > 1.0


def test_max_features_and_seed_determinism():
    X, y = datasets.make_friedman1(300, seed=5)
    a = DecisionTree("regression", max_features=3, seed=7).fit(X, y)
    b = DecisionTree("regression", max_features=3, seed=7).fit(X, y)
    c = DecisionTree("regression", max_features=3, seed=8).fit(X, y)
    np.testing.assert_array_equal(a.feature, b.feature)
    np.testing.assert_array_equal(a.threshold, b.threshold)
    assert a.feature.tolist() != c.feature.tolist()


def test_threshold_falls_back_when_midpoint_rounds_up():
    lo = 1.0 + np.finfo(float).eps
    hi = np.nextafter(lo, 2.0)
    assert lo / 2 + hi / 2 == hi  # the midpoint is not representable
    tree = DecisionTree("classification").fit(np.array([[lo], [hi]]), np.array([0, 1]))
    assert tree.threshold[0] == lo
    np.testing.assert_array_equal(tree.predict([[lo], [hi]]), [0, 1])


@pytest.mark.parametrize(
    "value,expected",
    [(None, 16), ("sqrt", 4), ("log2", 4), (5, 5), (0.5, 8), (0.01, 1)],
)
def test_resolve_max_features(value, expected):
    assert resolve_max_features(value, 16) == expected


@pytest.mark.parametrize("value", [0, 17, 1.5, "cube", True])
def test_resolve_max_features_rejects(value):
    with pytest.raises(ValueError):
        resolve_max_features(value, 16)


def test_bad_arguments():
    with pytest.raises(ValueError):
        DecisionTree("ranking")
    with pytest.raises(ValueError):
        DecisionTree("regression", criterion="gini")
    with pytest.raises(ValueError):
        DecisionTree(min_samples_leaf=0)
    with pytest.raises(ValueError):
        DecisionTree().fit(np.zeros(3), np.zeros(3))
    with pytest.raises(AttributeError):
        DecisionTree("regression").fit(np.zeros((2, 1)), np.zeros(2)).predict_proba(np.zeros((1, 1)))


def _no_ties_data(seed=0):
    # float32-exact values, because scikit-learn's trees work in float32
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, 4)).astype(np.float32).astype(float)
    y_reg = 2 * X[:, 0] + np.sin(X[:, 2]) + 0.1 * rng.normal(size=80)
    y_clf = (X[:, 0] + X[:, 1] ** 2 + 0.3 * rng.normal(size=80) > 0.5).astype(int)
    return X, y_reg, y_clf


def _assert_same_tree(ours, theirs):
    t = theirs.tree_
    assert ours.node_count == t.node_count
    np.testing.assert_array_equal(np.where(ours.feature == LEAF, -2, ours.feature), t.feature)
    internal = ours.feature != LEAF
    np.testing.assert_array_equal(ours.threshold[internal], t.threshold[internal])
    np.testing.assert_array_equal(ours.n_samples, t.n_node_samples)
    np.testing.assert_allclose(ours.impurity, t.impurity, atol=1e-12)


def test_regression_tree_matches_sklearn_exactly():
    from sklearn.tree import DecisionTreeRegressor

    X, y, _ = _no_ties_data()
    # leaves of at least 5 rows keep two splits from scoring exactly the same
    ours = DecisionTree("regression", min_samples_leaf=5).fit(X, y)
    theirs = DecisionTreeRegressor(min_samples_leaf=5, random_state=0).fit(X, y)
    _assert_same_tree(ours, theirs)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_, atol=1e-12)


def test_classification_tree_matches_sklearn_exactly():
    from sklearn.tree import DecisionTreeClassifier

    X, _, y = _no_ties_data()
    for criterion in ("gini", "entropy"):
        ours = DecisionTree("classification", criterion=criterion, max_depth=3, min_samples_leaf=5)
        theirs = DecisionTreeClassifier(
            criterion=criterion, max_depth=3, min_samples_leaf=5, random_state=0
        )
        ours.fit(X, y)
        theirs.fit(X, y)
        _assert_same_tree(ours, theirs)
        np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))
        np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X))
        np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_, atol=1e-12)
