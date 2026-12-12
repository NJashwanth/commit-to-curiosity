import numpy as np
import pytest

from tcfr import kuhn as K
from tcfr import strategy as S
from tcfr.cfr import VARIANTS, CFRSolver, log_checkpoints, solve
from tcfr.evaluate import exploitability
from tcfr.games import make
from tcfr.reference import ReferenceCFR
from tcfr.tree import build_tree


@pytest.mark.parametrize("name,iters", [("kuhn", 60), ("leduc", 6), ("rps2", 30)])
@pytest.mark.parametrize("plus", [False, True])
@pytest.mark.parametrize("alternating", [True, False])
def test_matches_reference_cfr(name, iters, plus, alternating):
    game = make(name)
    t = build_tree(game)
    fast = CFRSolver(t, "cfr+" if plus else "cfr", alternating=alternating)
    slow = ReferenceCFR(game, alternating=alternating, plus=plus)
    for _ in range(iters):
        fast.iterate()
        slow.iterate()
    assert np.abs(S.from_dict(t, slow.average()) - fast.average()).max() < 1e-12
    cur = {k: v for k, v in slow.current.items()}
    assert np.abs(S.from_dict(t, cur) - fast.current).max() < 1e-12


@pytest.mark.parametrize("variant", VARIANTS)
def test_kuhn_converges_to_theory(kuhn, variant):
    avg, solver = solve(kuhn, variant, 2000)
    assert solver.iteration == 2000
    expl = exploitability(kuhn, avg)
    assert expl < (3e-3 if variant == "cfr" else 1e-3)
    h = solver.run(1)
    assert h.last.value == pytest.approx(K.GAME_VALUE, abs=5e-3)
    chk = K.check(kuhn, avg)
    assert chk["in_range"] and chk["max_error"] < 0.05


def test_cfr_plus_kuhn_is_tight(kuhn):
    avg, _ = solve(kuhn, "cfr+", 5000)
    assert exploitability(kuhn, avg) < 1e-4
    assert K.check(kuhn, avg)["max_error"] < 5e-3


@pytest.mark.parametrize("variant", VARIANTS)
def test_leduc_improves(leduc, variant):
    s = CFRSolver(leduc, variant)
    hist = s.run(200, every=50)
    vals = [p.exploitability for p in hist.points]
    assert [p.iteration for p in hist.points] == [50, 100, 150, 200]
    assert vals[-1] < vals[0] < 0.5
    assert hist.last.seconds > 0 and hist.algo == variant


def test_rps_bonus_equilibrium():
    t = build_tree(make("rps2"))
    avg, _ = solve(t, "dcfr", 3000)
    assert exploitability(t, avg) < 1e-3
    # With rock wins paying 2, the equilibrium is rock 1/4, paper 1/2, scissors 1/4.
    assert avg[t.sa_slice(0)] == pytest.approx([0.25, 0.5, 0.25], abs=1e-2)


def test_callback_and_names(kuhn):
    seen = []
    s = CFRSolver(kuhn, "cfr", alternating=False)
    assert s.name == "cfr (simultaneous)"
    s.run(10, every=5, callback=seen.append)
    assert [c.iteration for c in seen] == [5, 10]
    with pytest.raises(ValueError):
        CFRSolver(kuhn, "magic")
    assert CFRSolver(kuhn, "lcfr").gamma == 1.0


def test_log_checkpoints():
    pts = log_checkpoints(1000)
    assert pts[0] == 1 and pts[-1] == 1000 and pts == sorted(set(pts))
    assert log_checkpoints(5)[-1] == 5


def test_kuhn_check_rejects_other_games(leduc):
    with pytest.raises(ValueError):
        K.check(leduc, leduc.uniform())
    fam = K.family(0.2)
    assert fam["K:"] == pytest.approx(0.6) and fam["Q:pb"] == pytest.approx(0.2 + 1 / 3)
