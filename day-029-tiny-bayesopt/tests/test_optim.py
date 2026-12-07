import numpy as np
import pytest

from tbo import functions, optim


def rosen(x):
    f = functions.get("rosenbrock2")(x[None, :])[0]
    g = np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])
    return f, g


def test_lbfgs_rosenbrock():
    r = optim.lbfgs(rosen, [-1.2, 1.0], gtol=1e-8)
    assert r.converged
    assert np.allclose(r.x, [1, 1], atol=1e-5)
    assert r.nit < 60


def test_lbfgs_quadratic_high_dim():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 30))
    Q = A @ A.T + 30 * np.eye(30)
    b = rng.normal(size=30)
    r = optim.lbfgs(lambda x: (0.5 * x @ Q @ x - b @ x, Q @ x - b), np.zeros(30), gtol=1e-10)
    assert np.allclose(r.x, np.linalg.solve(Q, b), atol=1e-8)


def test_lbfgs_starts_at_optimum():
    r = optim.lbfgs(lambda x: (float(x @ x), 2 * x), np.zeros(3))
    assert r.converged and r.nit == 0


def test_lbfgs_rejects_bad_start():
    with pytest.raises(ValueError):
        optim.lbfgs(lambda x: (np.inf, x), np.zeros(2))


def test_lbfgs_backs_off_from_infinite_region():
    # f is finite only for x < 1; the minimum of (x-2)^2 inside is at the wall
    def f(x):
        if x[0] >= 1:
            return np.inf, np.zeros(1)
        return float((x[0] - 2) ** 2 - np.log(1 - x[0])), np.array([2 * (x[0] - 2) + 1 / (1 - x[0])])

    r = optim.lbfgs(f, [0.0])
    assert r.x[0] < 1
    # analytic minimizer of (x-2)^2 - log(1-x): 2(x-2)(1-x) + 1 = 0
    x = (3 - np.sqrt(3)) / 2
    assert r.x[0] == pytest.approx(x, abs=1e-5)


def test_max_iter_reported():
    r = optim.lbfgs(rosen, [-1.2, 1.0], max_iter=3)
    assert not r.converged and r.message == "max iterations reached"


def test_line_search_failure_on_non_descent():
    # gradient that lies: claims descent but f goes up in every direction tried
    r = optim.lbfgs(lambda x: (float(x @ x), -np.ones_like(x)), np.zeros(2))
    assert not r.converged
    assert r.message == "line search failed"


def test_cubic_min_edge_cases():
    assert optim._cubic_min(0, 1, -1, 1, 0.5, 0.5) is not None
    assert optim._cubic_min(0, np.inf, -1, 1, 0, 1) is None
    assert optim._cubic_min(0, 0, 2, 1, 4 / 3, 2) is None  # negative radicand: no minimum


def test_box_roundtrip_and_minimize():
    b = np.array([[-1.0, 3.0], [0.0, 2.0]])
    x = np.array([0.5, 1.5])
    assert np.allclose(optim.to_box(optim.from_box(x, b), b), x)
    # unconstrained minimum at (5, -3) is outside; the box minimum is at the corner (3, 0)
    r = optim.minimize_box(lambda z: (float(((z - [5, -3]) ** 2).sum()), 2 * (z - [5, -3])), x, b)
    assert np.allclose(r.x, [3, 0], atol=1e-3)
    # interior minimum is found exactly
    r = optim.minimize_box(lambda z: (float(((z - [1, 1]) ** 2).sum()), 2 * (z - [1, 1])), x, b)
    assert np.allclose(r.x, [1, 1], atol=1e-6)


def test_numeric_grad_matches_analytic():
    fg = optim.numeric_grad(lambda x: rosen(x)[0])
    x = np.array([0.3, -0.7])
    assert np.allclose(fg(x)[1], rosen(x)[1], rtol=1e-6)
