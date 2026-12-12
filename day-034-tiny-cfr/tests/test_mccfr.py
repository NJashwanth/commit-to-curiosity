import numpy as np
import pytest

from tcfr.cfr import CFRSolver
from tcfr.evaluate import exploitability
from tcfr.mccfr import MCCFR


def first_iteration_regrets(tree):
    s = CFRSolver(tree, "cfr")
    s.iterate()
    p0 = (tree.iset_player == 0)[tree.sa_iset]
    return np.where(p0, s.regrets, 0.0)


@pytest.mark.parametrize("scheme,n,tol", [("external", 20000, 0.03), ("outcome", 60000, 0.06)])
def test_sampled_regrets_are_unbiased(kuhn, scheme, n, tol):
    """Averaged over many samples at the uniform strategy, one sampled update
    for player 0 equals full-width CFR's counterfactual regrets."""
    m = MCCFR(kuhn, scheme, seed=7)
    acc = np.zeros(kuhn.n_sa)
    for _ in range(n):
        m.regrets = [0.0] * kuhn.n_sa
        if scheme == "external":
            m._external(0, 0)
        else:
            m._outcome(0, 0, 1.0, 1.0, 1.0)
        acc += m.regrets
    assert np.abs(acc / n - first_iteration_regrets(kuhn)).max() < tol


@pytest.mark.parametrize("scheme,limit", [("external", 0.02), ("outcome", 0.06)])
def test_kuhn_converges(kuhn, scheme, limit):
    m = MCCFR(kuhn, scheme, seed=3)
    hist = m.run(20000, every=10000)
    assert [p.iteration for p in hist.points] == [10000, 20000]
    assert hist.last.exploitability < limit
    assert hist.last.value == pytest.approx(-1 / 18, abs=0.03)
    assert m.visits > 20000


def test_leduc_external_improves(leduc):
    m = MCCFR(leduc, "external", seed=1)
    seen = []
    m.run(3000, every=1000, callback=seen.append)
    assert seen[-1].exploitability < seen[0].exploitability < 1.5
    assert seen[-1].seconds > 0


def test_seeded_runs_repeat_and_strategies_are_valid(kuhn):
    a = MCCFR(kuhn, "outcome", seed=5)
    b = MCCFR(kuhn, "outcome", seed=5)
    for _ in range(300):
        a.iterate()
        b.iterate()
    assert a.totals == b.totals and a.visits == b.visits
    for s in (a.average(), a.current()):
        assert np.allclose(np.add.reduceat(s, kuhn.iset_offset), 1.0)
    assert exploitability(kuhn, a.average()) < 0.46
    assert a.name == "mccfr-os" and MCCFR(kuhn).name == "mccfr-es"


def test_bad_scheme_and_sampler_edge(kuhn):
    with pytest.raises(ValueError):
        MCCFR(kuhn, "chance")
    m = MCCFR(kuhn)
    m.rng.random = lambda: 0.9999999999999999
    assert m._sample([0.3, 0.3, 0.3]) == 2  # rounding falls through to the last action
