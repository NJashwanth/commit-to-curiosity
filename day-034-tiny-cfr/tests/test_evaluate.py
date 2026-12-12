import numpy as np
import pytest

from tcfr import reference as R
from tcfr import strategy as S
from tcfr.evaluate import Plan, expected_value, exploitability, nash_conv, normalize, regret_matching
from tcfr.games import make
from tcfr.tree import build_tree

from .conftest import random_strategy


def test_uniform_known_values(kuhn, leduc):
    # Both numbers are the published uniform-policy values (OpenSpiel tests).
    assert exploitability(kuhn, kuhn.uniform()) == pytest.approx(0.458333333333333)
    assert nash_conv(leduc, leduc.uniform()) == pytest.approx(4.747222222222222)
    assert expected_value(kuhn, kuhn.uniform()) == pytest.approx(0.125)
    assert R.expected_value(make("kuhn"), {}) == pytest.approx(0.125)


@pytest.mark.parametrize("name", ["kuhn", "leduc", "rps2", "leduc4"])
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_reference(name, seed):
    game = make(name)
    t = build_tree(game)
    sigma = random_strategy(t, seed)
    d = S.to_dict(t, sigma)
    plan = Plan(t)
    assert expected_value(t, sigma, plan) == pytest.approx(R.expected_value(game, d), abs=1e-12)
    for p in (0, 1):
        assert plan.best_response(sigma, p)[0] == pytest.approx(R.best_response_value(game, d, p), abs=1e-12)
    assert exploitability(t, sigma, plan) == pytest.approx(R.exploitability(game, d), abs=1e-12)


def test_best_response_is_pure_and_achieves_its_value(leduc):
    plan = Plan(leduc)
    sigma = random_strategy(leduc, 3)
    for p in (0, 1):
        val, br = plan.best_response(sigma, p)
        mine = (leduc.iset_player == p)[leduc.sa_iset]
        assert set(np.unique(br[mine])) <= {0.0, 1.0}
        assert np.allclose(np.add.reduceat(br, leduc.iset_offset), 1.0)
        assert np.array_equal(br[~mine], sigma[~mine])
        v = plan.values(br)[0]
        assert (v if p == 0 else -v) == pytest.approx(val)
        assert val >= (1 if p == 0 else -1) * plan.values(sigma)[0] - 1e-12


def test_exploitability_nonnegative_and_reach(kuhn):
    plan = Plan(kuhn)
    for seed in range(5):
        assert exploitability(kuhn, random_strategy(kuhn, seed), plan) >= 0
    r = plan.reach(kuhn.uniform())
    assert r.shape == (3, kuhn.n_nodes)
    term = kuhn.kind == 0
    assert (r[0] * r[1] * r[2])[term].sum() == pytest.approx(1.0)


def test_rps_equilibrium():
    t = build_tree(make("rps"))
    assert exploitability(t, t.uniform()) == pytest.approx(0.0, abs=1e-15)
    rock = S.from_dict(t, {"p0": [1, 0, 0], "p1": [1, 0, 0]})
    assert exploitability(t, rock) == pytest.approx(1.0)


def test_regret_matching_and_normalize(kuhn):
    r = np.zeros(kuhn.n_sa)
    r[0], r[1] = 3.0, 1.0
    r[2], r[3] = -1.0, -2.0
    s = regret_matching(kuhn, r)
    assert s[:4].tolist() == [0.75, 0.25, 0.5, 0.5]
    tot = np.zeros(kuhn.n_sa)
    tot[0] = 2.0
    n = normalize(kuhn, tot)
    assert n[:4].tolist() == [1.0, 0.0, 0.5, 0.5]
