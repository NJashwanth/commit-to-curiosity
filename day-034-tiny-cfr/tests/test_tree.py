from dataclasses import dataclass

import numpy as np
import pytest

from tcfr.games import make
from tcfr.tree import CHANCE_NODE, DECISION, TERMINAL, build_tree


def test_sizes_match_openspiel(kuhn, leduc):
    assert kuhn.summary() == {"nodes": 58, "terminals": 30, "infosets": 12, "infosets_p0": 6,
                              "infosets_p1": 6, "sa_pairs": 24, "depth": 6}
    s = leduc.summary()
    assert (s["nodes"], s["terminals"], s["infosets"]) == (9457, 5520, 936)
    assert s["infosets_p0"] == s["infosets_p1"] == 468


@pytest.mark.parametrize("name", ["kuhn", "leduc", "rps", "leduc4"])
def test_structure(name):
    t = build_tree(make(name))
    ids = np.arange(1, t.n_nodes)
    assert (t.parent[1:] < ids).all()
    for lo, hi in t.levels:
        assert (t.depth[lo:hi] == t.depth[lo]).all()
    nonterm = np.flatnonzero(t.kind != TERMINAL)
    assert (t.first_child[nonterm] > nonterm).all()
    for n in nonterm[:200]:
        kids = np.arange(t.first_child[n], t.first_child[n] + t.num_children[n])
        assert (t.parent[kids] == n).all()
        if t.kind[n] == CHANCE_NODE:
            assert t.edge_prob[kids].sum() == pytest.approx(1.0)
            assert (t.edge_owner[kids] == 2).all() and (t.edge_sa[kids] == -1).all()
        else:
            i = t.infoset[n]
            assert t.kind[n] == DECISION
            assert list(t.edge_sa[kids]) == list(range(t.iset_offset[i], t.iset_offset[i] + t.iset_nactions[i]))
            assert (t.edge_owner[kids] == t.player[n]).all()
    assert (t.utility[t.kind != TERMINAL] == 0).all()
    u = t.uniform()
    assert np.allclose(np.add.reduceat(u, t.iset_offset), 1.0)
    assert len(t.infosets_of(0)) + len(t.infosets_of(1)) == t.n_infosets
    for i in range(t.n_infosets):
        assert t.key_index[t.keys[i]] == i


def test_kuhn_keys(kuhn):
    assert set(kuhn.keys) == {"J:", "Q:", "K:", "J:p", "Q:p", "K:p", "J:b", "Q:b", "K:b",
                              "J:pb", "Q:pb", "K:pb"}
    assert kuhn.action_names(kuhn.key_index["K:"]) == ["p", "b"]
    assert kuhn.sa_slice(kuhn.key_index["K:"]).stop - kuhn.sa_slice(kuhn.key_index["K:"]).start == 2


@dataclass(frozen=True)
class Bad:
    """A broken game: one infoset key for different action sets or depths."""
    moves: tuple = ()
    mode: str = "actions"

    def is_terminal(self):
        return len(self.moves) == (3 if self.mode == "depth" else 2)

    def is_chance(self):
        return False

    def player(self):
        return 0

    def legal_actions(self):
        if self.mode == "actions" and self.moves == (1,):
            return [0]
        return [0, 1]

    def chance_outcomes(self):
        return []

    def child(self, a):
        if self.mode == "depth" and self.moves == () and a == 1:
            return Bad((1, 1), self.mode)
        return Bad(self.moves + (a,), self.mode)

    def payoff(self):
        return 0.0

    def infoset_key(self):
        return "same" if self.moves else "root"


class BadGame:
    name = "bad"

    def __init__(self, mode):
        self.mode = mode

    def initial_state(self):
        return Bad((), self.mode)

    def action_name(self, a):
        return str(a)


def test_inconsistent_infosets_are_rejected():
    with pytest.raises(ValueError, match="inconsistent"):
        build_tree(BadGame("actions"))
    with pytest.raises(ValueError, match="depths"):
        build_tree(BadGame("depth"))


class BadChance(BadGame):
    def initial_state(self):
        class S(Bad):
            def is_chance(self):
                return True

            def chance_outcomes(self):
                return [(0, 0.5), (1, 0.4)]
        return S()


def test_bad_chance_probabilities():
    with pytest.raises(ValueError, match="sum"):
        build_tree(BadChance("actions"))
