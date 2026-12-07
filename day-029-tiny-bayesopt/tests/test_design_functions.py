import numpy as np
import pytest

from tbo import design, functions


def test_bounds_validation():
    with pytest.raises(ValueError):
        design.as_bounds([0.0, 1.0])
    with pytest.raises(ValueError):
        design.as_bounds([[1.0, 0.0]])


def test_unit_roundtrip():
    b = [[-5, 10], [0, 15]]
    x = np.array([[0.0, 7.5], [10, 0]])
    u = design.to_unit(x, b)
    assert np.allclose(u, [[1 / 3, 0.5], [1, 0]])
    assert np.allclose(design.from_unit(u, b), x)


def test_uniform_inside_box():
    rng = np.random.default_rng(0)
    x = design.uniform(500, [[-1, 2], [3, 4]], rng)
    assert x.shape == (500, 2)
    assert np.all(x[:, 0] >= -1) and np.all(x[:, 0] <= 2)
    assert np.all(x[:, 1] >= 3) and np.all(x[:, 1] <= 4)


@pytest.mark.parametrize("iters", [0, 20])
def test_latin_hypercube_one_point_per_stratum(iters):
    rng = np.random.default_rng(1)
    n = 17
    x = design.latin_hypercube(n, [[0, 1]] * 3, rng, iters=iters)
    strata = np.floor(x * n).astype(int)
    for j in range(3):
        assert sorted(strata[:, j]) == list(range(n))


def test_maximin_improves_spread():
    n = 20
    plain = [design._min_dist(design.latin_hypercube(n, [[0, 1]] * 2, np.random.default_rng(s))) for s in range(10)]
    better = [design._min_dist(design.latin_hypercube(n, [[0, 1]] * 2, np.random.default_rng(s), iters=50)) for s in range(10)]
    assert np.mean(better) > np.mean(plain)


def test_latin_hypercube_rejects_zero():
    with pytest.raises(ValueError):
        design.latin_hypercube(0, [[0, 1]], np.random.default_rng(0))
    one = design.latin_hypercube(1, [[0, 1]], np.random.default_rng(0), iters=5)
    assert one.shape == (1, 1)


@pytest.mark.parametrize("name", list(functions.FUNCTIONS))
def test_known_minimum(name):
    fn = functions.get(name)
    assert fn(fn.x_min)[0] == pytest.approx(fn.f_min, abs=1e-5)
    # nothing in a big random sample beats the known minimum
    rng = np.random.default_rng(0)
    xs = design.uniform(20000, fn.bounds, rng)
    assert fn(xs).min() >= fn.f_min - 1e-9


def test_branin_has_three_minima():
    fn = functions.get("branin")
    xs = np.array([[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]])
    assert np.allclose(fn(xs), fn.f_min, atol=1e-5)


def test_function_errors():
    with pytest.raises(KeyError):
        functions.get("nope")
    with pytest.raises(ValueError):
        functions.get("branin")(np.zeros((1, 3)))
    assert functions.get("hartmann6").dim == 6
