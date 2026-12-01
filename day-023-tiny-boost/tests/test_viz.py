import numpy as np

import viz
from tree import DecisionTree


def test_learning_curves(tmp_path):
    curves = {"lr 0.1": (np.linspace(1, 0.1, 10), np.linspace(1, 0.3, 10))}
    path = viz.learning_curves(curves, tmp_path / "sub" / "lc.png", "title", "RMSE")
    assert path.exists() and path.stat().st_size > 1000


def test_decision_boundaries(tmp_path):
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1, 0, 1])
    models = {"tree": DecisionTree().fit(X, y)}
    path = viz.decision_boundaries(models, X, y, tmp_path / "db.png", resolution=20)
    assert path.stat().st_size > 1000


def test_importances(tmp_path):
    path = viz.importances({"a": [0.5, 0.5], "b": [0.9, 0.1]}, ["x0", "x1"], tmp_path / "imp.png", "t")
    assert path.stat().st_size > 1000
