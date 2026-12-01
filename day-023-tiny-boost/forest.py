"""A random forest: many deep trees, each on a bootstrap sample of the rows,
each split choosing among a random subset of the features.
"""

from __future__ import annotations

import numpy as np

from metrics import accuracy, r2
from tree import DecisionTree


class RandomForest:
    def __init__(
        self,
        task: str = "classification",
        n_estimators: int = 100,
        criterion: str | None = None,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features="default",
        bootstrap: bool = True,
        oob_score: bool = False,
        seed: int | None = 0,
    ):
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if oob_score and not bootstrap:
            raise ValueError("oob_score needs bootstrap=True")
        self.task = task
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        # scikit-learn's defaults: sqrt(d) features for classification, all for regression
        if max_features == "default":
            max_features = "sqrt" if task == "classification" else None
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(y)
        rng = np.random.default_rng(self.seed)
        classification = self.task == "classification"
        self.classes_ = np.unique(y) if classification else None
        self.n_features_ = X.shape[1]
        self.estimators_ = []
        self.in_bag_ = []
        width = len(self.classes_) if classification else 1
        oob_sum = np.zeros((n, width))
        oob_count = np.zeros(n)
        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(2**31 - 1))
            if self.bootstrap:
                rows = rng.integers(0, n, size=n)
            else:
                rows = np.arange(n)
            tree = DecisionTree(
                self.task,
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=tree_seed,
            )
            if classification:
                tree.fit(X[rows], y[rows], classes=self.classes_)
            else:
                tree.fit(X[rows], y[rows])
            self.estimators_.append(tree)
            in_bag = np.zeros(n, dtype=bool)
            in_bag[rows] = True
            self.in_bag_.append(in_bag)
            if self.oob_score:
                out = ~in_bag
                if out.any():
                    oob_sum[out] += self._tree_output(tree, X[out])
                    oob_count[out] += 1
        if self.oob_score:
            self._score_oob(y, oob_sum, oob_count)
        return self

    def _tree_output(self, tree, X):
        if self.task == "classification":
            return tree.predict_proba(X)
        return tree.predict(X)[:, None]

    def _score_oob(self, y, oob_sum, oob_count):
        seen = oob_count > 0
        if not seen.any():
            raise ValueError("no row was ever out of bag; use more trees")
        avg = oob_sum[seen] / oob_count[seen, None]
        if self.task == "classification":
            self.oob_decision_ = avg
            self.oob_score_ = accuracy(y[seen], self.classes_[np.argmax(avg, axis=1)])
        else:
            self.oob_prediction_ = avg[:, 0]
            self.oob_score_ = r2(y[seen], avg[:, 0])
        self.oob_coverage_ = float(seen.mean())

    def predict_proba(self, X) -> np.ndarray:
        if self.task != "classification":
            raise AttributeError("predict_proba is only for classification forests")
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict_proba(X) for t in self.estimators_], axis=0)

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.task == "classification":
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)

    @property
    def feature_importances_(self) -> np.ndarray:
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        total = imp.sum()
        return imp / total if total > 0 else imp
