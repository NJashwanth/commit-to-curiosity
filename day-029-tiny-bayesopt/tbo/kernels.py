"""Covariance functions with analytic gradients.

Every hyperparameter is positive and is optimized in log space, so each kernel
exposes ``theta`` (the log of its free hyperparameters, flattened) and
``bounds`` (log-space bounds, shape (p, 2)). Calling a kernel with
``eval_gradient=True`` returns K and dK/dtheta with shape (n, n, p).

Kernels compose with ``+`` and ``*``, so ``Constant(1.0) * RBF(0.5) + White(1e-3)``
is a scaled RBF plus learned observation noise. Names follow scikit-learn's
(ExpSineSquared is ``Periodic`` here) so the two can be compared directly.
"""
from __future__ import annotations

import numpy as np

_SQRT3 = np.sqrt(3.0)
_SQRT5 = np.sqrt(5.0)


class Kernel:
    """Base class: subclasses implement hyperparameters(), _eval() and __repr__."""

    # ----- hyperparameters -------------------------------------------------
    def hyperparameters(self) -> list[tuple[object, str]]:  # pragma: no cover - abstract
        """List of (owner leaf kernel, parameter name), in theta order, free ones only."""
        raise NotImplementedError

    @property
    def theta(self) -> np.ndarray:
        parts = [np.log(np.atleast_1d(owner.values[name])) for owner, name in self.hyperparameters()]
        return np.concatenate(parts) if parts else np.zeros(0)

    @theta.setter
    def theta(self, theta) -> None:
        theta = np.asarray(theta, dtype=float)
        i = 0
        for owner, name in self.hyperparameters():
            shape = np.shape(owner.values[name])
            size = int(np.prod(shape))
            owner.values[name] = np.exp(theta[i : i + size]).reshape(shape)
            i += size
        if i != theta.size:
            raise ValueError(f"expected {i} hyperparameters, got {theta.size}")

    @property
    def bounds(self) -> np.ndarray:
        rows = []
        for owner, name in self.hyperparameters():
            size = np.atleast_1d(owner.values[name]).size
            lo, hi = owner.param_bounds[name]
            rows += [[np.log(lo), np.log(hi)]] * size
        return np.array(rows, dtype=float).reshape(-1, 2)

    @property
    def n_params(self) -> int:
        return self.theta.size

    def named_theta(self) -> dict[str, np.ndarray]:
        out = {}
        for owner, name in self.hyperparameters():
            key = f"{type(owner).__name__}.{name}"
            while key in out:
                key += "'"
            out[key] = np.array(owner.values[name], dtype=float)
        return out

    def clone(self) -> "Kernel":
        import copy

        return copy.deepcopy(self)

    # ----- evaluation ------------------------------------------------------
    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if Y is not None:
            if eval_gradient:
                raise ValueError("gradients are only available for K(X, X)")
            Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return self._eval(X, Y, eval_gradient)

    def _eval(self, X, Y, eval_gradient):  # pragma: no cover - abstract
        raise NotImplementedError

    def diag(self, X) -> np.ndarray:
        """k(x, x) for every row, without building the n x n matrix."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self._diag(X)

    def _diag(self, X) -> np.ndarray:
        # Stationary and periodic kernels are 1 on the diagonal.
        return np.ones(len(X))

    # ----- composition -----------------------------------------------------
    def __add__(self, other):
        return Sum(self, _wrap(other))

    def __radd__(self, other):
        return Sum(_wrap(other), self)

    def __mul__(self, other):
        return Product(self, _wrap(other))

    def __rmul__(self, other):
        return Product(_wrap(other), self)


def _wrap(k):
    if isinstance(k, Kernel):
        return k
    if isinstance(k, (int, float, np.number)) and not isinstance(k, bool):
        return Constant(float(k))
    raise TypeError(f"cannot combine a kernel with {type(k).__name__}")


class Leaf(Kernel):
    """A kernel with its own named, positive hyperparameters."""

    def __init__(self, values: dict, param_bounds: dict, fixed=()):
        self.values = {k: np.array(v, dtype=float) for k, v in values.items()}
        for k, v in self.values.items():
            if np.any(v <= 0):
                raise ValueError(f"{type(self).__name__}.{k} must be positive")
        self.param_bounds = dict(param_bounds)
        self.fixed = set(fixed)

    def hyperparameters(self):
        return [(self, k) for k in self.values if k not in self.fixed]

    def _free(self, name: str) -> bool:
        return name not in self.fixed

    def _stack(self, grads: dict, n: int) -> np.ndarray:
        cols = [np.atleast_3d(grads[k]).reshape(n, n, -1) for k in self.values if self._free(k)]
        return np.concatenate(cols, axis=2) if cols else np.zeros((n, n, 0))

    def __repr__(self):
        def fmt(v):
            v = np.asarray(v)
            return f"{float(v):.4g}" if v.ndim == 0 else "[" + ", ".join(f"{x:.4g}" for x in v) + "]"

        args = ", ".join(f"{k}={fmt(v)}" for k, v in self.values.items())
        return f"{type(self).__name__}({args})"


class Constant(Leaf):
    """k(x, y) = c. Multiplied into another kernel it sets the signal variance."""

    def __init__(self, value: float = 1.0, bounds=(1e-5, 1e5), fixed: bool = False):
        super().__init__({"value": value}, {"value": bounds}, ("value",) if fixed else ())

    def _eval(self, X, Y, eval_gradient):
        c = float(self.values["value"])
        K = np.full((len(X), len(X) if Y is None else len(Y)), c)
        if not eval_gradient:
            return K
        return K, self._stack({"value": K.copy()}, len(X))

    def _diag(self, X):
        return np.full(len(X), float(self.values["value"]))


class White(Leaf):
    """k(x, y) = s * [x is y]. Learned observation noise; zero between different sets."""

    def __init__(self, noise: float = 1.0, bounds=(1e-8, 1e2), fixed: bool = False):
        super().__init__({"noise": noise}, {"noise": bounds}, ("noise",) if fixed else ())

    def _eval(self, X, Y, eval_gradient):
        s = float(self.values["noise"])
        if Y is not None:
            return np.zeros((len(X), len(Y)))
        K = s * np.eye(len(X))
        if not eval_gradient:
            return K
        return K, self._stack({"noise": K.copy()}, len(X))

    def _diag(self, X):
        return np.full(len(X), float(self.values["noise"]))


class Stationary(Leaf):
    """Base for kernels of a scaled distance r^2 = sum_j (x_j - y_j)^2 / l_j^2.

    ``lengthscale`` may be a scalar (isotropic) or a vector (ARD)."""

    def __init__(self, lengthscale=1.0, bounds=(1e-3, 1e3), fixed: bool = False, extra=None, extra_bounds=None):
        values = {"lengthscale": lengthscale}
        pb = {"lengthscale": bounds}
        values.update(extra or {})
        pb.update(extra_bounds or {})
        super().__init__(values, pb, ("lengthscale",) if fixed else ())

    def _scaled_sq(self, X, Y):
        ls = self.values["lengthscale"]
        if ls.ndim == 1 and ls.size != X.shape[1]:
            raise ValueError(f"ARD lengthscale has {ls.size} entries for {X.shape[1]} inputs")
        A = X / ls
        B = A if Y is None else Y / ls
        diff = A[:, None, :] - B[None, :, :]
        return diff * diff  # (n, m, d): per-dimension scaled squared distances

    def _eval(self, X, Y, eval_gradient):
        d2 = self._scaled_sq(X, Y)
        r2 = d2.sum(axis=2)
        K, dK_dr2_times = self._profile(r2, eval_gradient)
        if not eval_gradient:
            return K
        # dK/dlog l_j = -2 * dK/d(r2) * d2_j  (since d r2 / d log l_j = -2 d2_j)
        if self.values["lengthscale"].ndim == 0:
            g_ls = dK_dr2_times(r2)
        else:
            g_ls = dK_dr2_times(r2)[:, :, None] / np.where(r2 > 0, r2, 1.0)[:, :, None] * d2
        grads = {"lengthscale": g_ls}
        grads.update(self._extra_grads(r2))
        return K, self._stack(grads, len(X))

    def _profile(self, r2, eval_gradient):  # pragma: no cover - abstract
        """Return K(r2) and a function giving dK/dlog(l) for an isotropic lengthscale
        evaluated at r2 (for ARD it is split across dimensions in proportion to d2_j)."""
        raise NotImplementedError

    def _extra_grads(self, r2):
        return {}


class RBF(Stationary):
    """Squared exponential: k = exp(-r^2 / 2). Infinitely smooth."""

    def _profile(self, r2, eval_gradient):
        K = np.exp(-0.5 * r2)
        return K, (lambda r2_: K * r2_)


class Matern(Stationary):
    """Matern kernel with nu in {0.5, 1.5, 2.5}. nu=0.5 is the exponential kernel."""

    def __init__(self, lengthscale=1.0, nu: float = 2.5, bounds=(1e-3, 1e3), fixed: bool = False):
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5 or 2.5")
        self.nu = nu
        super().__init__(lengthscale, bounds, fixed)

    def _profile(self, r2, eval_gradient):
        r = np.sqrt(np.maximum(r2, 0.0))
        if self.nu == 0.5:
            E = np.exp(-r)
            K = E
            # dK/dlog l = K * r^2 / r = K * r
            return K, (lambda r2_: E * r)
        if self.nu == 1.5:
            E = np.exp(-_SQRT3 * r)
            K = (1 + _SQRT3 * r) * E
            return K, (lambda r2_: 3.0 * E * r2_)
        E = np.exp(-_SQRT5 * r)
        K = (1 + _SQRT5 * r + 5.0 / 3.0 * r2) * E
        return K, (lambda r2_: 5.0 / 3.0 * (1 + _SQRT5 * r) * E * r2_)

    def __repr__(self):
        return super().__repr__()[:-1] + f", nu={self.nu})"


class RationalQuadratic(Stationary):
    """k = (1 + r^2 / (2 alpha))^(-alpha): a scale mixture of RBFs (isotropic only)."""

    def __init__(self, lengthscale=1.0, alpha=1.0, bounds=(1e-3, 1e3), alpha_bounds=(1e-3, 1e3), fixed: bool = False):
        if np.ndim(lengthscale) != 0:
            raise ValueError("RationalQuadratic takes a scalar lengthscale")
        super().__init__(lengthscale, bounds, fixed, extra={"alpha": alpha}, extra_bounds={"alpha": alpha_bounds})

    def _profile(self, r2, eval_gradient):
        a = float(self.values["alpha"])
        base = 1 + r2 / (2 * a)
        K = base**-a
        return K, (lambda r2_: r2_ * base ** (-a - 1))

    def _extra_grads(self, r2):
        a = float(self.values["alpha"])
        base = 1 + r2 / (2 * a)
        K = base**-a
        return {"alpha": K * a * (-np.log(base) + (r2 / (2 * a)) / base)}


class Periodic(Leaf):
    """ExpSineSquared: k = exp(-2 sin^2(pi |x - y| / p) / l^2). Repeats exactly every p.

    Meant for one input (time). On a Euclidean distance in two or more
    dimensions it is not guaranteed to be positive semi-definite."""

    def __init__(self, lengthscale=1.0, period=1.0, bounds=(1e-3, 1e3), period_bounds=(1e-3, 1e3), fixed=()):
        super().__init__({"lengthscale": lengthscale, "period": period},
                         {"lengthscale": bounds, "period": period_bounds}, fixed)

    def _eval(self, X, Y, eval_gradient):
        l = float(self.values["lengthscale"])
        p = float(self.values["period"])
        B = X if Y is None else Y
        diff = X[:, None, :] - B[None, :, :]
        d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        arg = np.pi * d / p
        s, c = np.sin(arg), np.cos(arg)
        K = np.exp(-2 * s * s / (l * l))
        if not eval_gradient:
            return K
        grads = {
            "lengthscale": K * 4 * s * s / (l * l),
            "period": K * 4 * s * c * arg / (l * l),
        }
        return K, self._stack(grads, len(X))


class Sum(Kernel):
    def __init__(self, k1: Kernel, k2: Kernel):
        self.k1, self.k2 = k1, k2

    def hyperparameters(self):
        return self.k1.hyperparameters() + self.k2.hyperparameters()

    def _eval(self, X, Y, eval_gradient):
        if not eval_gradient:
            return self.k1._eval(X, Y, False) + self.k2._eval(X, Y, False)
        K1, G1 = self.k1._eval(X, Y, True)
        K2, G2 = self.k2._eval(X, Y, True)
        return K1 + K2, np.concatenate([G1, G2], axis=2)

    def _diag(self, X):
        return self.k1._diag(X) + self.k2._diag(X)

    def __repr__(self):
        return f"{self.k1!r} + {self.k2!r}"


class Product(Kernel):
    def __init__(self, k1: Kernel, k2: Kernel):
        self.k1, self.k2 = k1, k2

    def hyperparameters(self):
        return self.k1.hyperparameters() + self.k2.hyperparameters()

    def _eval(self, X, Y, eval_gradient):
        if not eval_gradient:
            return self.k1._eval(X, Y, False) * self.k2._eval(X, Y, False)
        K1, G1 = self.k1._eval(X, Y, True)
        K2, G2 = self.k2._eval(X, Y, True)
        return K1 * K2, np.concatenate([G1 * K2[:, :, None], G2 * K1[:, :, None]], axis=2)

    def _diag(self, X):
        return self.k1._diag(X) * self.k2._diag(X)

    def __repr__(self):
        def wrap(k):
            return f"({k!r})" if isinstance(k, Sum) else repr(k)

        return f"{wrap(self.k1)} * {wrap(self.k2)}"
