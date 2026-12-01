"""Gradient boosting: add small regression trees one at a time, each fitted to
the negative gradient of the loss at the current prediction.

Regression uses squared loss, so each tree fits the residuals y - F.
Binary classification uses log loss on the raw score F (the log odds). The
tree is grown on the gradient y - p, then each leaf gets a Newton step,
sum(y - p) / sum(p (1 - p)), instead of the mean gradient.
"""

from __future__ import annotations

import numpy as np

from metrics import log_loss, train_test_split
from tree import LEAF, DecisionTree


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class GradientBoosting:
    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_leaf: int = 1,
        max_features=None,
        subsample: float = 1.0,
        n_iter_no_change: int | None = None,
        validation_fraction: float = 0.1,
        tol: float = 1e-4,
        seed: int | None = 0,
    ):
        if task not in ("classification", "regression"):
            raise ValueError("task must be classification or regression")
        if n_estimators < 1 or learning_rate <= 0:
            raise ValueError("n_estimators >= 1 and learning_rate > 0")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1]")
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.n_iter_no_change = n_iter_no_change
        self.validation_fraction = validation_fraction
        self.tol = tol
        self.seed = seed

    # --------------------------------------------------------------- losses

    def _encode(self, y):
        if self.task == "regression":
            return np.asarray(y, dtype=float)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("classification boosting here is binary only")
        return (np.asarray(y) == self.classes_[1]).astype(float)

    def _loss(self, y, raw):
        if self.task == "regression":
            return float(np.mean((y - raw) ** 2) / 2)
        return log_loss(y, sigmoid(raw))

    def _init_raw(self, y):
        if self.task == "regression":
            return float(np.mean(y))
        p = np.clip(np.mean(y), 1e-15, 1 - 1e-15)
        return float(np.log(p / (1 - p)))

    # ------------------------------------------------------------------ fit

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = self._encode(y)
        rng = np.random.default_rng(self.seed)
        X_val = y_val = None
        if self.n_iter_no_change is not None:
            X, X_val, y, y_val = train_test_split(
                X,
                y,
                test_size=self.validation_fraction,
                seed=int(rng.integers(2**31 - 1)),
                stratify=self.task == "classification",
            )
        n = len(y)
        self.n_features_ = X.shape[1]
        self.init_ = self._init_raw(y)
        raw = np.full(n, self.init_)
        raw_val = None if X_val is None else np.full(len(y_val), self.init_)
        self.estimators_ = []
        self.train_loss_ = [self._loss(y, raw)]
        self.validation_loss_ = [] if X_val is None else [self._loss(y_val, raw_val)]
        best_val, since_best = np.inf, 0
        n_sub = max(1, int(self.subsample * n))

        for _ in range(self.n_estimators):
            rows = np.arange(n) if n_sub == n else np.sort(rng.choice(n, n_sub, replace=False))
            if self.task == "regression":
                gradient = y - raw  # negative gradient of squared loss
            else:
                p = sigmoid(raw)
                gradient = y - p  # negative gradient of log loss
            tree = DecisionTree(
                "regression",
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=int(rng.integers(2**31 - 1)),
            ).fit(X[rows], gradient[rows])
            if self.task == "classification":
                self._newton_leaves(tree, X[rows], gradient[rows], p[rows])
            self.estimators_.append(tree)
            raw = raw + self.learning_rate * tree.predict(X)
            self.train_loss_.append(self._loss(y, raw))

            if X_val is not None:
                raw_val = raw_val + self.learning_rate * tree.predict(X_val)
                val = self._loss(y_val, raw_val)
                self.validation_loss_.append(val)
                if val < best_val - self.tol:
                    best_val, since_best = val, 0
                else:
                    since_best += 1
                    if since_best >= self.n_iter_no_change:
                        break
        self.n_estimators_ = len(self.estimators_)
        return self

    @staticmethod
    def _newton_leaves(tree, X, gradient, p):
        """Replace each leaf's mean gradient with one Newton step on log loss."""
        leaves = tree.apply(X)
        hessian = p * (1 - p)
        num = np.bincount(leaves, weights=gradient, minlength=tree.node_count)
        den = np.bincount(leaves, weights=hessian, minlength=tree.node_count)
        for leaf in np.flatnonzero(tree.feature == LEAF):
            tree.value[leaf, 0] = 0.0 if abs(den[leaf]) < 1e-150 else num[leaf] / den[leaf]

    # -------------------------------------------------------------- predict

    def staged_decision_function(self, X):
        """Raw score after each stage: the log odds, or the regression value."""
        X = np.asarray(X, dtype=float)
        raw = np.full(len(X), self.init_)
        for tree in self.estimators_:
            raw = raw + self.learning_rate * tree.predict(X)
            yield raw

    def decision_function(self, X) -> np.ndarray:
        raw = np.full(len(np.asarray(X)), self.init_)
        for raw in self.staged_decision_function(X):
            pass
        return raw

    def _proba(self, raw):
        p = sigmoid(raw)
        return np.column_stack([1 - p, p])

    def staged_predict_proba(self, X):
        self._need_classifier()
        for raw in self.staged_decision_function(X):
            yield self._proba(raw)

    def predict_proba(self, X) -> np.ndarray:
        self._need_classifier()
        return self._proba(self.decision_function(X))

    def staged_predict(self, X):
        for raw in self.staged_decision_function(X):
            yield self._label(raw)

    def predict(self, X) -> np.ndarray:
        return self._label(self.decision_function(X))

    def _label(self, raw):
        if self.task == "regression":
            return raw
        return self.classes_[(raw > 0).astype(int)]

    def _need_classifier(self):
        if self.task != "classification":
            raise AttributeError("probabilities are only for classification")

    @property
    def feature_importances_(self) -> np.ndarray:
        total = np.sum([t.feature_importances(normalize=False) for t in self.estimators_], axis=0)
        total = total / len(self.estimators_)
        s = total.sum()
        return total / s if s > 0 else total
