import numpy as np
import pytest

from tbo import bo, functions


@pytest.mark.parametrize("acq", ["ei", "pi", "lcb", "ts"])
def test_bo_beats_random_on_branin(acq):
    fn = functions.get("branin")
    regrets_bo, regrets_rs = [], []
    for seed in range(3):
        h = bo.optimize(fn, fn.bounds, n_iter=25, acquisition=acq, seed=seed, n_random=500)
        r = bo.optimize(fn, fn.bounds, n_iter=25, acquisition="random", seed=seed)
        regrets_bo.append(h.y_best - fn.f_min)
        regrets_rs.append(r.y_best - fn.f_min)
    assert np.median(regrets_bo) < np.median(regrets_rs)
    assert np.median(regrets_bo) < 0.2


def test_ei_nails_forrester():
    fn = functions.get("forrester")
    h = bo.optimize(fn, fn.bounds, n_iter=15, seed=0, n_random=300)
    assert h.y_best - fn.f_min < 1e-3
    assert abs(h.x_best[0] - fn.x_min[0]) < 0.01
    assert h.n_init == 4 and len(h.y) == 15
    assert np.all(np.diff(h.best_so_far) <= 0)
    assert len(h.kernels) == 11 and "Matern" in h.kernels[-1]


def test_ask_tell_and_callback():
    fn = functions.get("camel")
    opt = bo.BayesOpt(fn.bounds, n_init=5, seed=1, n_random=300)
    seen = []
    for _ in range(10):
        x = opt.suggest()
        assert np.all(x >= fn.bounds[:, 0]) and np.all(x <= fn.bounds[:, 1])
        opt.observe(x, fn(x)[0])
    assert len(opt.y) == 10
    h = bo.BayesOpt(fn.bounds, seed=2, n_random=200).run(fn, 6, callback=lambda i, x, y: seen.append(i))
    assert seen == list(range(6))
    assert h.seconds > 0


def test_validation():
    with pytest.raises(ValueError):
        bo.BayesOpt([[0, 1]], acquisition="nope")
    opt = bo.BayesOpt([[0, 1]])
    with pytest.raises(ValueError):
        opt.observe([0.1, 0.2], 1.0)
    with pytest.raises(ValueError):
        opt.observe([0.1], np.nan)


def test_initial_design_is_a_latin_hypercube():
    opt = bo.BayesOpt([[0, 10], [0, 10]], n_init=8, seed=0)
    xs = []
    for _ in range(8):
        x = opt.suggest()
        opt.observe(x, 0.0)
        xs.append(x)
    strata = np.floor(np.array(xs) / 10 * 8).astype(int)
    for j in range(2):
        assert sorted(strata[:, j]) == list(range(8))


def test_random_search_shape_and_default_kernel():
    fn = functions.get("hartmann3")
    h = bo.random_search(fn, fn.bounds, 50, seed=0)
    assert h.X.shape == (50, 3) and h.y.shape == (50,)
    assert bo.default_kernel(3).n_params == 5
