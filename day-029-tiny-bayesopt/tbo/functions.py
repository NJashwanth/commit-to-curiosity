"""Standard global optimization test functions with known minima.

Each function takes an array of shape (n, d) and returns shape (n,).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TestFunction:
    name: str
    f: Callable[[np.ndarray], np.ndarray]
    bounds: np.ndarray
    f_min: float
    x_min: np.ndarray  # one global minimizer

    @property
    def dim(self) -> int:
        return self.bounds.shape[0]

    def __call__(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self.dim:
            raise ValueError(f"{self.name} expects {self.dim} inputs, got {x.shape[1]}")
        return self.f(x)


def _forrester(x):
    t = x[:, 0]
    return (6 * t - 2) ** 2 * np.sin(12 * t - 4)


def _branin(x):
    x1, x2 = x[:, 0], x[:, 1]
    a, b, c = 1.0, 5.1 / (4 * np.pi**2), 5 / np.pi
    r, s, t = 6.0, 10.0, 1 / (8 * np.pi)
    return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


def _camel(x):
    x1, x2 = x[:, 0], x[:, 1]
    return (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2


_H3_A = np.array([[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]])
_H3_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
_H6_A = np.array([
    [10, 3, 17, 3.5, 1.7, 8],
    [0.05, 10, 17, 0.1, 8, 14],
    [3, 3.5, 1.7, 10, 17, 8],
    [17, 8, 0.05, 10, 0.1, 14],
])
_H6_P = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886],
    [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650],
    [4047, 8828, 8732, 5743, 1091, 381],
])
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def _hartmann(A, P):
    def f(x):
        inner = np.einsum("ij,nij->ni", A, (x[:, None, :] - P[None, :, :]) ** 2)
        return -np.exp(-inner) @ _ALPHA

    return f


def _ackley(x):
    d = x.shape[1]
    a = -20 * np.exp(-0.2 * np.sqrt(np.sum(x**2, axis=1) / d))
    b = -np.exp(np.sum(np.cos(2 * np.pi * x), axis=1) / d)
    return a + b + 20 + np.e


def _rosenbrock(x):
    return np.sum(100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1 - x[:, :-1]) ** 2, axis=1)


def _make() -> dict[str, TestFunction]:
    fs = [
        TestFunction("forrester", _forrester, np.array([[0.0, 1.0]]), -6.020740055767083, np.array([0.7572487144081974])),
        TestFunction("branin", _branin, np.array([[-5.0, 10.0], [0.0, 15.0]]), 0.39788735772973816, np.array([np.pi, 2.275])),
        TestFunction("camel", _camel, np.array([[-3.0, 3.0], [-2.0, 2.0]]), -1.0316284534898774, np.array([0.08984201368301331, -0.7126564032704135])),
        TestFunction("hartmann3", _hartmann(_H3_A, _H3_P), np.array([[0.0, 1.0]] * 3), -3.862782147819745, np.array([0.114614, 0.555649, 0.852547])),
        TestFunction("hartmann6", _hartmann(_H6_A, _H6_P), np.array([[0.0, 1.0]] * 6), -3.3223680114155147, np.array([0.20168952, 0.15001069, 0.47687398, 0.27533243, 0.31165162, 0.65730054])),
        TestFunction("ackley2", _ackley, np.array([[-5.0, 5.0]] * 2), 0.0, np.zeros(2)),
        TestFunction("ackley5", _ackley, np.array([[-5.0, 5.0]] * 5), 0.0, np.zeros(5)),
        TestFunction("rosenbrock2", _rosenbrock, np.array([[-2.0, 2.0]] * 2), 0.0, np.ones(2)),
    ]
    return {f.name: f for f in fs}


FUNCTIONS: dict[str, TestFunction] = _make()


def get(name: str) -> TestFunction:
    try:
        return FUNCTIONS[name]
    except KeyError:
        raise KeyError(f"unknown function {name!r}; choose from {', '.join(FUNCTIONS)}") from None
