import numpy as np
import pytest

import datasets
from boosting import GradientBoosting, sigmoid
from metrics import accuracy, log_loss, rmse, train_test_split
from tree import LEAF


def test_sigmoid_is_stable():
    np.testing.assert_allclose(sigmoid(np.array([0.0, 1000.0, -1000.0])), [0.5, 1.0, 0.0], atol=1e-12)


def test_regression_starts_from_mean_and_first_stage_is_shrunk_residual_tree():
    X, y = datasets.make_friedman1(200, seed=0)
    gbm = GradientBoosting("regression", n_estimators=1, learning_rate=0.5).fit(X, y)
    assert gbm.init_ == pytest.approx(y.mean())
    tree = gbm.estimators_[0]
    # each leaf holds the mean residual of its rows
    leaves = tree.apply(X)
    for leaf in np.unique(leaves):
        assert tree.value[leaf, 0] == pytest.approx(np.mean(y[leaves == leaf] - y.mean()))
    np.testing.assert_allclose(gbm.predict(X), y.mean() + 0.5 * tree.predict(X))


def test_classification_init_is_log_odds_and_leaves_are_newton_steps():
    X, y = datasets.make_moons(300, seed=1)
    y = np.where(np.arange(300) < 30, 1, y)  # make the classes unbalanced
    gbm = GradientBoosting("classification", n_estimators=2, max_depth=2).fit(X, y)
    p0 = y.mean()
    assert gbm.init_ == pytest.approx(np.log(p0 / (1 - p0)))
    tree = gbm.estimators_[0]
    leaves = tree.apply(X)
    for leaf in np.flatnonzero(tree.feature == LEAF):
        rows = leaves == leaf
        expected = np.sum(y[rows] - p0) / np.sum(np.full(rows.sum(), p0 * (1 - p0)))
        assert tree.value[leaf, 0] == pytest.approx(expected)


def test_regression_train_loss_drops_every_stage():
    X, y = datasets.make_friedman1(300, seed=2)
    gbm = GradientBoosting("regression", n_estimators=60, learning_rate=0.1).fit(X, y)
    losses = np.array(gbm.train_loss_)
    assert len(losses) == 61
    assert np.all(np.diff(losses) < 0)


def test_classification_train_loss_drops_every_stage():
    X, y = datasets.make_moons(300, noise=0.3, seed=3)
    gbm = GradientBoosting("classification", n_estimators=60, learning_rate=0.1).fit(X, y)
    assert np.all(np.diff(gbm.train_loss_) < 0)
    assert gbm.train_loss_[-1] == pytest.approx(log_loss(y, gbm.predict_proba(X)))


def test_learning_rate_shrinks_each_step():
    X, y = datasets.make_friedman1(200, seed=4)
    slow = GradientBoosting("regression", n_estimators=5, learning_rate=0.05).fit(X, y)
    fast = GradientBoosting("regression", n_estimators=5, learning_rate=0.5).fit(X, y)
    assert slow.train_loss_[-1] > fast.train_loss_[-1]


def test_staged_predictions_end_at_final_prediction():
    X, y = datasets.make_moons(200, seed=5)
    gbm = GradientBoosting("classification", n_estimators=12).fit(X, y)
    stages = list(gbm.staged_predict_proba(X))
    assert len(stages) == 12
    np.testing.assert_allclose(stages[-1], gbm.predict_proba(X))
    labels = list(gbm.staged_predict(X))
    np.testing.assert_array_equal(labels[-1], gbm.predict(X))
    raw = list(gbm.staged_decision_function(X))
    np.testing.assert_allclose(raw[3], gbm.init_ + 0.1 * sum(t.predict(X) for t in gbm.estimators_[:4]))


def test_regression_staged_predict():
    X, y = datasets.make_friedman1(100, seed=0)
    gbm = GradientBoosting("regression", n_estimators=4).fit(X, y)
    stages = list(gbm.staged_predict(X))
    np.testing.assert_allclose(stages[-1], gbm.predict(X))
    with pytest.raises(AttributeError):
        gbm.predict_proba(X)


def test_string_labels():
    X, y = datasets.make_circles(200, seed=6)
    labels = np.where(y == 1, "inner", "outer")
    gbm = GradientBoosting("classification", n_estimators=30).fit(X, labels)
    np.testing.assert_array_equal(gbm.classes_, ["inner", "outer"])
    assert accuracy(labels, gbm.predict(X)) > 0.9


def test_good_generalisation():
    X, y = datasets.make_moons(600, noise=0.3, seed=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
    gbm = GradientBoosting("classification", n_estimators=100).fit(Xtr, ytr)
    assert accuracy(yte, gbm.predict(Xte)) > 0.88
    X, y = datasets.make_friedman1(800, seed=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
    gbm = GradientBoosting("regression", n_estimators=200).fit(Xtr, ytr)
    assert rmse(yte, gbm.predict(Xte)) < 1.75


def test_early_stopping_stops_and_tracks_validation():
    X, y = datasets.make_moons(400, noise=0.4, seed=8)
    gbm = GradientBoosting(
        "classification", n_estimators=500, learning_rate=0.5, n_iter_no_change=5, seed=0
    ).fit(X, y)
    assert gbm.n_estimators_ < 500
    assert len(gbm.validation_loss_) == gbm.n_estimators_ + 1
    best = int(np.argmin(gbm.validation_loss_))
    # it stopped 5 stages after the last real improvement
    assert gbm.n_estimators_ - best <= 5 + 1
    assert len(gbm.train_loss_) == gbm.n_estimators_ + 1


def test_no_early_stopping_runs_every_stage():
    X, y = datasets.make_friedman1(100, seed=0)
    gbm = GradientBoosting("regression", n_estimators=7).fit(X, y)
    assert gbm.n_estimators_ == 7 and gbm.validation_loss_ == []


def test_subsample_and_seed_determinism():
    X, y = datasets.make_friedman1(300, seed=9)
    a = GradientBoosting("regression", n_estimators=20, subsample=0.5, seed=1).fit(X, y)
    b = GradientBoosting("regression", n_estimators=20, subsample=0.5, seed=1).fit(X, y)
    c = GradientBoosting("regression", n_estimators=20, subsample=0.5, seed=2).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert not np.allclose(a.predict(X), c.predict(X))
    # each tree saw half the rows
    assert a.estimators_[0].n_samples[0] == 150


def test_classification_subsample_runs():
    X, y = datasets.make_moons(200, seed=0)
    gbm = GradientBoosting("classification", n_estimators=20, subsample=0.7).fit(X, y)
    assert accuracy(y, gbm.predict(X)) > 0.85


def test_feature_importances():
    X, y = datasets.make_friedman1(400, seed=10)
    imp = GradientBoosting("regression", n_estimators=50).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1.0)
    assert imp[:5].sum() > 0.95


def test_regression_boosting_matches_sklearn():
    from sklearn.ensemble import GradientBoostingRegressor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32).astype(float)
    y = 2 * X[:, 0] + np.sin(X[:, 2]) + 0.1 * rng.normal(size=200)
    ours = GradientBoosting("regression", n_estimators=50, max_depth=3, min_samples_leaf=5).fit(X, y)
    theirs = GradientBoostingRegressor(
        n_estimators=50, max_depth=3, min_samples_leaf=5, random_state=0
    ).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_, atol=1e-9)


def test_bad_arguments():
    with pytest.raises(ValueError):
        GradientBoosting("ranking")
    with pytest.raises(ValueError):
        GradientBoosting(n_estimators=0)
    with pytest.raises(ValueError):
        GradientBoosting(subsample=0.0)
    with pytest.raises(ValueError, match="binary"):
        GradientBoosting("classification").fit(np.zeros((3, 1)), np.array([0, 1, 2]))
