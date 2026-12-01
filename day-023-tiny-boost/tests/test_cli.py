import io

import numpy as np
import pytest

import cli
from boosting import GradientBoosting
from forest import RandomForest
from tree import DecisionTree


def run(argv):
    out = io.StringIO()
    result = cli.main(argv, out=out)
    return result, out.getvalue()


def test_fit_gbm_classification():
    model, text = run(
        ["fit", "--model", "gbm", "--task", "classification", "--data", "moons", "--n-estimators", "20"]
    )
    assert isinstance(model, GradientBoosting)
    assert "test: accuracy" in text and "log_loss" in text and "stages: 20" in text


def test_fit_forest_regression_with_trees_alias():
    model, text = run(
        ["fit", "--model", "forest", "--task", "regression", "--data", "friedman", "--trees", "5", "--n-samples", "150"]
    )
    assert isinstance(model, RandomForest) and len(model.estimators_) == 5
    assert "rmse" in text and "r2" in text and "oob" in text


def test_fit_tree_infers_task():
    model, text = run(["fit", "--model", "tree", "--data", "circles", "--max-depth", "3"])
    assert isinstance(model, DecisionTree) and model.depth <= 3
    assert "nodes:" in text


def test_task_mismatch_exits():
    with pytest.raises(SystemExit, match="regression dataset"):
        run(["fit", "--data", "friedman", "--task", "classification"])


def test_importance_ranks_breast_cancer_features():
    imp, text = run(["importance", "--model", "gbm", "--data", "breast_cancer", "--n-estimators", "20", "--top", "5"])
    assert imp.shape == (30,)
    lines = text.strip().splitlines()
    assert len(lines) == 6
    assert "concave points" in text
    assert lines[1].rstrip().endswith("#" * 40)


def test_importance_with_no_splits_prints_no_bars():
    imp, text = run(["importance", "--model", "tree", "--data", "friedman", "--max-depth", "0", "--top", "3"])
    assert np.all(imp == 0)
    assert "#" not in text


def test_build_model_rejects_unknown():
    with pytest.raises(ValueError):
        cli.build_model("svm", "classification")


def test_multiclass_score_skips_log_loss():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 2])
    tree = DecisionTree().fit(X, y)
    assert cli.score(tree, "classification", X, y) == {"accuracy": 1.0}
