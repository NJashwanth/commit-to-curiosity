import numpy as np
import pytest

from tcfr import bots as B
from tcfr.cfr import solve
from tcfr.evaluate import exploitability
from tcfr.games import make
from tcfr.play import play
from tcfr.tree import build_tree


@pytest.mark.parametrize("name", B.BOTS)
def test_bots_are_valid_pure_strategies(leduc, kuhn, name):
    for t in (leduc, kuhn):
        s = B.bot(t, name)
        assert np.allclose(np.add.reduceat(s, t.iset_offset), 1.0)
        if name != "random":
            assert set(np.unique(s)) <= {0.0, 1.0}


def test_bot_rules(kuhn, leduc):
    raiser = B.bot(leduc, "raiser")
    i = leduc.key_index["Js:-:rr"]  # raise cap reached: call
    assert leduc.action_names(i) == ["f", "c"] and raiser[leduc.sa_slice(i)].tolist() == [0, 1]
    honest = B.bot(leduc, "honest")
    assert honest[leduc.sa_slice(leduc.key_index["Js:-:cr"])].tolist() == [1, 0, 0]  # fold J
    assert honest[leduc.sa_slice(leduc.key_index["Ks:-:"])].tolist() == [0, 1]  # raise K
    assert honest[leduc.sa_slice(leduc.key_index["Js:Jh:rc/"])].tolist() == [0, 1]  # raise a pair
    assert honest[leduc.sa_slice(leduc.key_index["Qs:-:r"])].tolist() == [0, 1, 0]  # call Q
    kh = B.bot(kuhn, "honest")
    assert kh[kuhn.sa_slice(kuhn.key_index["Q:b"])].tolist() == [0, 1]
    assert kh[kuhn.sa_slice(kuhn.key_index["J:pb"])].tolist() == [1, 0]
    caller = B.bot(kuhn, "caller")
    assert caller[kuhn.sa_slice(kuhn.key_index["J:"])].tolist() == [1, 0]
    assert B.bot(kuhn, "raiser")[kuhn.sa_slice(kuhn.key_index["J:"])].tolist() == [0, 1]
    with pytest.raises(ValueError):
        B.bot(kuhn, "shark")
    with pytest.raises(ValueError):
        B.bot(build_tree(make("rps")), "caller")
    assert B.bot(build_tree(make("leduc4")), "honest").size == build_tree(make("leduc4")).n_sa


def test_head_to_head(kuhn):
    avg, _ = solve(kuhn, "cfr+", 2000)
    for name in B.BOTS:
        b = B.bot(kuhn, name)
        assert B.head_to_head(kuhn, avg, b) > -1e-3  # an equilibrium never loses on average
        assert B.head_to_head(kuhn, b, b) == pytest.approx(0.0)
        assert B.head_to_head(kuhn, avg, b) == pytest.approx(-B.head_to_head(kuhn, b, avg))
    assert B.best_response_win(kuhn, avg) == pytest.approx(exploitability(kuhn, avg))


def scripted(answers):
    it = iter(answers)

    def ask(_prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return ask


def test_play_kuhn_and_leduc(kuhn, leduc):
    out = []
    total = play(kuhn, B.bot(kuhn, "caller"), hands=4, seed=1, ask=scripted(["x", "b"] * 10), say=out.append)
    text = "\n".join(out)
    assert "please type one of p, b" in text and "Running total" in text
    assert isinstance(total, float)
    out = []
    play(leduc, B.bot(leduc, "caller"), hands=3, seed=2, ask=scripted(["c"] * 20), say=out.append)
    text = "\n".join(out)
    assert "board" in text and "bot: call" in text and "Running total" in text


def test_play_stops_on_eof(kuhn):
    out = []
    total = play(kuhn, kuhn.uniform(), hands=10, seed=0, ask=scripted([]), say=out.append)
    assert total == 0 and "stopping" in out[-1]
