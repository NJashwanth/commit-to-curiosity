import numpy as np
import pytest

import datasets
from forest import RandomForest
from metrics import accuracy, r2, rmse, train_test_split
from tree import DecisionTree


def test_bootstrap_rows_and_oob_share():
    X, y = datasets.make_moons(400, seed=0)
    forest = RandomForest(n_estimators=20, seed=1).fit(X, y)
    for in_bag in forest.in_bag_:
        # a bootstrap sample leaves out about 1/e of the rows
        assert 0.30 < 1 - in_bag.mean() < 0.44
    assert not np.array_equal(forest.in_bag_[0], forest.in_bag_[1])


def test_no_bootstrap_uses_every_row():
    X, y = datasets.make_moons(100, seed=0)
    forest = RandomForest(n_estimators=3, bootstrap=False, seed=1).fit(X, y)
    assert all(b.all() for b in forest.in_bag_)


def test_classification_beats_a_single_tree():
    X, y = datasets.make_moons(600, noise=0.35, seed=2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
    tree_acc = accuracy(yte, DecisionTree().fit(Xtr, ytr).predict(Xte))
    forest_acc = accuracy(yte, RandomForest(n_estimators=40, seed=0).fit(Xtr, ytr).predict(Xte))
    assert forest_acc > tree_acc
    assert forest_acc > 0.85


def test_regression_beats_a_single_tree():
    X, y = datasets.make_friedman1(500, seed=3)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
    tree_err = rmse(yte, DecisionTree("regression").fit(Xtr, ytr).predict(Xte))
    forest = RandomForest("regression", n_estimators=30, max_features=0.5, seed=0).fit(Xtr, ytr)
    assert rmse(yte, forest.predict(Xte)) < 0.8 * tree_err


def test_probabilities_are_tree_averages():
    X, y = datasets.make_circles(200, seed=4)
    forest = RandomForest(n_estimators=5, seed=0).fit(X, y)
    proba = forest.predict_proba(X)
    manual = np.mean([t.predict_proba(X) for t in forest.estimators_], axis=0)
    np.testing.assert_allclose(proba, manual)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_regression_prediction_is_tree_mean():
    X, y = datasets.make_friedman1(100, seed=0)
    forest = RandomForest("regression", n_estimators=4, seed=0).fit(X, y)
    manual = np.mean([t.predict(X) for t in forest.estimators_], axis=0)
    np.testing.assert_allclose(forest.predict(X), manual)
    with pytest.raises(AttributeError):
        forest.predict_proba(X)


def test_oob_score_sanity_classification():
    X, y = datasets.make_moons(600, noise=0.3, seed=5)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=1)
    forest = RandomForest(n_estimators=60, oob_score=True, seed=0).fit(Xtr, ytr)
    test_acc = accuracy(yte, forest.predict(Xte))
    train_acc = accuracy(ytr, forest.predict(Xtr))
    # OOB is an honest estimate: near the test score, well below training accuracy
    assert forest.oob_coverage_ == 1.0
    assert abs(forest.oob_score_ - test_acc) < 0.06
    assert forest.oob_score_ < train_acc
    assert forest.oob_decision_.shape == (len(ytr), 2)


def test_oob_score_sanity_regression():
    X, y = datasets.make_friedman1(500, seed=6)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=2)
    forest = RandomForest("regression", n_estimators=50, oob_score=True, seed=0).fit(Xtr, ytr)
    assert abs(forest.oob_score_ - r2(yte, forest.predict(Xte))) < 0.08
    assert 0.6 < forest.oob_score_ < 1.0
    assert forest.oob_prediction_.shape == (len(ytr),)


def test_oob_needs_out_of_bag_rows():
    X = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="out of bag"):
        # with one tree and two rows, about half of seeds draw both rows
        for seed in range(20):
            RandomForest(n_estimators=1, oob_score=True, seed=seed).fit(X, np.array([0, 1]))


def test_missing_class_in_bootstrap_keeps_columns():
    X = np.arange(30, dtype=float)[:, None]
    y = np.array([0] * 28 + [1, 2])
    forest = RandomForest(n_estimators=10, seed=0).fit(X, y)
    assert forest.predict_proba(X).shape == (30, 3)


def test_seed_determinism():
    X, y = datasets.make_friedman1(200, seed=7)
    a = RandomForest("regression", n_estimators=8, seed=3).fit(X, y).predict(X[:20])
    b = RandomForest("regression", n_estimators=8, seed=3).fit(X, y).predict(X[:20])
    c = RandomForest("regression", n_estimators=8, seed=4).fit(X, y).predict(X[:20])
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_feature_importances():
    X, y = datasets.make_friedman1(400, seed=8)
    imp = RandomForest("regression", n_estimators=10, seed=0).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert np.argsort(imp)[-1] in (0, 1, 3)
    assert imp[5:].sum() < 0.15


def test_default_max_features():
    assert RandomForest("classification").max_features == "sqrt"
    assert RandomForest("regression").max_features is None
    assert RandomForest("regression", max_features=0.3).max_features == 0.3


def test_bad_arguments():
    with pytest.raises(ValueError):
        RandomForest(n_estimators=0)
    with pytest.raises(ValueError):
        RandomForest(bootstrap=False, oob_score=True)
