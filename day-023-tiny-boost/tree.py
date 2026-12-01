"""A CART decision tree for classification and regression, in NumPy.

The tree is stored as flat arrays (one slot per node), the way scikit-learn
does it. Fitting is depth first. At each node, every candidate feature is
sorted once; prefix sums over the sorted targets then give the impurity of
every possible split in one vectorized pass.
"""

from __future__ import annotations

import numpy as np

LEAF = -1
EPSILON = np.finfo(float).eps  # same "pure node" cut-off as scikit-learn

CRITERIA = {
    "classification": ("gini", "entropy"),
    "regression": ("mse",),
}


def _gini(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    p = counts / n[..., None]
    return 1.0 - np.sum(p * p, axis=-1)


def _entropy(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    p = counts / n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(p * logs, axis=-1)


def _mse(sums: np.ndarray, sq_sums: np.ndarray, n: np.ndarray) -> np.ndarray:
    mean = sums / n
    return np.maximum(sq_sums / n - mean * mean, 0.0)


def resolve_max_features(max_features, n_features: int) -> int:
    """Turn None, an int, a float fraction, "sqrt" or "log2" into a count."""
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(max_features, (int, np.integer)) and not isinstance(max_features, bool):
        if not 1 <= max_features <= n_features:
            raise ValueError("max_features must be between 1 and n_features")
        return int(max_features)
    if isinstance(max_features, float):
        if not 0.0 < max_features <= 1.0:
            raise ValueError("a float max_features must be in (0, 1]")
        return max(1, int(max_features * n_features))
    raise ValueError(f"bad max_features {max_features!r}")


class DecisionTree:
    def __init__(
        self,
        task: str = "classification",
        criterion: str | None = None,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features=None,
        seed: int | None = 0,
    ):
        if task not in CRITERIA:
            raise ValueError(f"task must be one of {sorted(CRITERIA)}")
        criterion = criterion or CRITERIA[task][0]
        if criterion not in CRITERIA[task]:
            raise ValueError(f"criterion {criterion!r} does not fit a {task} tree")
        if min_samples_leaf < 1 or min_samples_split < 2:
            raise ValueError("min_samples_leaf >= 1 and min_samples_split >= 2")
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.seed = seed

    # ------------------------------------------------------------------ fit

    def fit(self, X, y, classes=None):
        """Grow the tree. classes fixes the label set (used by the forest)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X must be 2D with one row per target")
        self.n_features_ = X.shape[1]
        self._k = resolve_max_features(self.max_features, self.n_features_)
        self._rng = np.random.default_rng(self.seed)
        if self.task == "classification":
            self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
            target = np.searchsorted(self.classes_, y)
            if np.any(self.classes_[np.minimum(target, len(self.classes_) - 1)] != y):
                raise ValueError("y has labels outside classes")
            self._targets = np.eye(len(self.classes_))[target]
        else:
            target = y.astype(float)
            self._targets = target[:, None]

        self.feature, self.threshold, self.left, self.right = [], [], [], []
        self.value, self.impurity, self.n_samples = [], [], []
        self._n_total = len(y)
        self._build(X, np.arange(len(y)))
        self.feature = np.array(self.feature, dtype=int)
        self.threshold = np.array(self.threshold, dtype=float)
        self.left = np.array(self.left, dtype=int)
        self.right = np.array(self.right, dtype=int)
        self.value = np.array(self.value, dtype=float)
        self.impurity = np.array(self.impurity, dtype=float)
        self.n_samples = np.array(self.n_samples, dtype=int)
        del self._targets, self._rng
        return self

    def _node_stats(self, idx):
        t = self._targets[idx]
        n = len(idx)
        if self.task == "classification":
            counts = t.sum(axis=0)
            value = counts / n
            imp = self._class_impurity(counts[None], np.array([n], dtype=float))[0]
        else:
            s, sq = t[:, 0].sum(), (t[:, 0] ** 2).sum()
            value = np.array([s / n])
            imp = float(_mse(np.array(s), np.array(sq), np.array(float(n))))
        return value, float(imp)

    def _class_impurity(self, counts, n):
        return _gini(counts, n) if self.criterion == "gini" else _entropy(counts, n)

    def _new_node(self, value, impurity, n):
        self.feature.append(LEAF)
        self.threshold.append(np.nan)
        self.left.append(LEAF)
        self.right.append(LEAF)
        self.value.append(value)
        self.impurity.append(impurity)
        self.n_samples.append(n)
        return len(self.feature) - 1

    def _build(self, X, root_idx):
        stack = [(root_idx, 0, None, False)]
        while stack:
            idx, depth, parent, is_right = stack.pop()
            value, imp = self._node_stats(idx)
            node = self._new_node(value, imp, len(idx))
            if parent is not None:
                (self.right if is_right else self.left)[parent] = node
            n = len(idx)
            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf
                or imp <= EPSILON
            ):
                continue
            split = self.best_split(X[idx], self._targets[idx], imp)
            if split is None:
                continue
            f, thr, gain = split
            weighted = n / self._n_total * gain
            if weighted < self.min_impurity_decrease:
                continue
            go_left = X[idx, f] <= thr
            self.feature[node] = f
            self.threshold[node] = thr
            # pop order: left child is built first, like scikit-learn
            stack.append((idx[~go_left], depth + 1, node, True))
            stack.append((idx[go_left], depth + 1, node, False))

    def best_split(self, Xn, Tn, parent_impurity):
        """Best (feature, threshold, impurity decrease) at a node, or None.

        The decrease is parent impurity minus the size-weighted child impurities.
        """
        n = len(Xn)
        leaf = self.min_samples_leaf
        features = np.arange(self.n_features_)
        if self._k < self.n_features_:
            features = np.sort(self._rng.choice(self.n_features_, self._k, replace=False))
        # split after position i puts i+1 samples on the left
        positions = np.arange(leaf - 1, n - leaf)
        n_left = (positions + 1).astype(float)
        n_right = n - n_left
        # sort every candidate feature once, all columns in one call
        order = np.argsort(Xn[:, features], axis=0, kind="stable")  # (n, k)
        xs = np.take_along_axis(Xn[:, features], order, axis=0)
        valid = xs[positions] < xs[positions + 1]  # no split between equal values
        if not valid.any():
            return None
        ts = Tn[order]  # (n, k, outputs): targets in each feature's sorted order
        nl = n_left[:, None]
        nr = n_right[:, None]
        if self.task == "classification":
            csum = np.cumsum(ts, axis=0)  # prefix class counts
            left = csum[positions]
            right = csum[-1] - left
            child = (
                nl * self._class_impurity(left, np.broadcast_to(nl, left.shape[:2]))
                + nr * self._class_impurity(right, np.broadcast_to(nr, right.shape[:2]))
            ) / n
        else:
            t = ts[..., 0]
            cs, csq = np.cumsum(t, axis=0), np.cumsum(t * t, axis=0)  # prefix sums
            ls, lsq = cs[positions], csq[positions]
            child = (nl * _mse(ls, lsq, nl) + nr * _mse(cs[-1] - ls, csq[-1] - lsq, nr)) / n
        score = np.where(valid, parent_impurity - child, -np.inf)  # (positions, k)
        # feature-major argmax: the first feature wins a tie, then the first position
        j, i = np.unravel_index(int(np.argmax(score.T)), score.T.shape)
        lo, hi = xs[positions[i], j], xs[positions[i] + 1, j]
        thr = lo / 2.0 + hi / 2.0
        if thr >= hi or thr < lo:  # float rounding at the midpoint
            thr = lo
        return int(features[j]), float(thr), float(score[i, j])

    # -------------------------------------------------------------- predict

    def apply(self, X) -> np.ndarray:
        """Index of the leaf each row lands in."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = self.feature[node] != LEAF
        while active.any():
            rows = np.flatnonzero(active)
            cur = node[rows]
            go_left = X[rows, self.feature[cur]] <= self.threshold[cur]
            node[rows] = np.where(go_left, self.left[cur], self.right[cur])
            active[rows] = self.feature[node[rows]] != LEAF
        return node

    def predict_proba(self, X) -> np.ndarray:
        if self.task != "classification":
            raise AttributeError("predict_proba is only for classification trees")
        return self.value[self.apply(X)]

    def predict(self, X) -> np.ndarray:
        leaves = self.apply(X)
        if self.task == "classification":
            return self.classes_[np.argmax(self.value[leaves], axis=1)]
        return self.value[leaves, 0]

    # ---------------------------------------------------------- inspection

    @property
    def node_count(self) -> int:
        return len(self.feature)

    @property
    def depth(self) -> int:
        depths = np.zeros(self.node_count, dtype=int)
        for node in range(self.node_count):  # parents always come before children
            if self.feature[node] != LEAF:
                depths[self.left[node]] = depths[node] + 1
                depths[self.right[node]] = depths[node] + 1
        return int(depths.max())

    @property
    def n_leaves(self) -> int:
        return int(np.sum(self.feature == LEAF))

    def feature_importances(self, normalize: bool = True) -> np.ndarray:
        """Total impurity decrease from splits on each feature, weighted by samples."""
        out = np.zeros(self.n_features_)
        for node in np.flatnonzero(self.feature != LEAF):
            l, r = self.left[node], self.right[node]
            out[self.feature[node]] += (
                self.n_samples[node] * self.impurity[node]
                - self.n_samples[l] * self.impurity[l]
                - self.n_samples[r] * self.impurity[r]
            )
        out /= self.n_samples[0]
        total = out.sum()
        if normalize and total > 0:
            out = out / total
        return out

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.feature_importances()
