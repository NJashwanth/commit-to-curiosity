"""Cross-check tiny-cfr against DeepMind's OpenSpiel.

    pip install open_spiel
    python scripts/oracle.py [--kuhn-iters 1000] [--leduc-iters 100]

1. Walks OpenSpiel's kuhn_poker and leduc_poker trees in lockstep with ours:
   same node kinds, players, legal actions, chance probabilities and payoffs,
   and the same partition into information sets (a bijection between
   OpenSpiel's information state strings and our keys).
2. Runs OpenSpiel's CFRSolver, CFRPlusSolver, LCFRSolver and DCFRSolver next
   to ours and compares the average strategies and their exploitability.
3. Scores our best Leduc strategy with OpenSpiel's own exploitability code.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyspiel  # noqa: E402
from open_spiel.python import policy as osp  # noqa: E402
from open_spiel.python.algorithms import cfr as os_cfr  # noqa: E402
from open_spiel.python.algorithms import discounted_cfr as os_dcfr  # noqa: E402
from open_spiel.python.algorithms import exploitability as os_expl  # noqa: E402

from tcfr.cfr import CFRSolver  # noqa: E402
from tcfr.evaluate import Plan, exploitability  # noqa: E402
from tcfr.games import make  # noqa: E402
from tcfr.tree import CHANCE_NODE, DECISION, TERMINAL, build_tree  # noqa: E402

PAIRS = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}


def lockstep(tree, sgame) -> dict[str, int]:
    """Return OpenSpiel infostate string -> our infoset id, checking every node."""
    mapping: dict[str, int] = {}
    stack = [(sgame.new_initial_state(), 0)]
    visited = 0
    while stack:
        s, n = stack.pop()
        visited += 1
        if s.is_terminal():
            assert tree.kind[n] == TERMINAL, n
            assert abs(s.returns()[0] - tree.utility[n]) < 1e-12, (n, s.returns())
            continue
        kids = range(tree.first_child[n], tree.first_child[n] + tree.num_children[n])
        if s.is_chance_node():
            assert tree.kind[n] == CHANCE_NODE
            outs = s.chance_outcomes()
            assert len(outs) == tree.num_children[n]
            for (a, p), c in zip(outs, kids):
                assert abs(p - tree.edge_prob[c]) < 1e-12
                stack.append((s.child(a), c))
            continue
        assert tree.kind[n] == DECISION and s.current_player() == tree.player[n]
        i = int(tree.infoset[n])
        assert list(s.legal_actions()) == tree.iset_actions[i]
        key = s.information_state_string()
        assert mapping.setdefault(key, i) == i, f"{key} maps to two of our infosets"
        for a, c in zip(s.legal_actions(), kids):
            stack.append((s.child(a), c))
    assert visited == tree.n_nodes
    assert len(set(mapping.values())) == len(mapping) == tree.n_infosets, "partition differs"
    return mapping


def from_spiel(tree, mapping, tab: osp.TabularPolicy) -> np.ndarray:
    out = np.empty(tree.n_sa)
    for key, i in mapping.items():
        row = tab.action_probability_array[tab.state_lookup[key]]
        out[tree.sa_slice(i)] = row[tree.iset_actions[i]]
    return out


def to_spiel(tree, mapping, sgame, strategy) -> osp.TabularPolicy:
    tab = osp.TabularPolicy(sgame)
    for key, i in mapping.items():
        row = tab.action_probability_array[tab.state_lookup[key]]
        row[:] = 0.0
        row[tree.iset_actions[i]] = strategy[tree.sa_slice(i)]
    return tab


SOLVERS = {
    "cfr": os_cfr.CFRSolver,
    "cfr+": os_cfr.CFRPlusSolver,
    "lcfr": os_dcfr.LCFRSolver,
    "dcfr": os_dcfr.DCFRSolver,
}


def compare(name: str, iters: int, marks: set[int]) -> None:
    sgame = pyspiel.load_game(PAIRS[name])
    tree = build_tree(make(name))
    plan = Plan(tree)
    t0 = time.perf_counter()
    mapping = lockstep(tree, sgame)
    print(f"\n{name}: {tree.n_nodes:,} nodes and {tree.n_infosets} infosets match OpenSpiel node for node "
          f"({time.perf_counter() - t0:.1f}s)")
    print(f"{'variant':<8}{'iter':>6}{'ours':>14}{'OpenSpiel':>14}{'|diff|':>10}{'max policy diff':>17}"
          f"{'ours s':>8}{'OS s':>8}")
    for variant, cls in SOLVERS.items():
        ours = CFRSolver(tree, variant, plan=plan)
        theirs = cls(sgame)
        t_ours = t_os = 0.0
        for k in range(1, iters + 1):
            a = time.perf_counter()
            ours.iterate()
            b = time.perf_counter()
            theirs.evaluate_and_update_policy()
            c = time.perf_counter()
            t_ours += b - a
            t_os += c - b
            if k in marks:
                mine = ours.average()
                tab = theirs.average_policy()
                e_ours = exploitability(tree, mine, plan)
                e_os = os_expl.exploitability(sgame, tab)
                diff = np.abs(from_spiel(tree, mapping, tab) - mine).max()
                print(f"{variant:<8}{k:>6}{e_ours:>14.6e}{e_os:>14.6e}{abs(e_ours - e_os):>10.1e}{diff:>17.1e}"
                      f"{t_ours:>8.2f}{t_os:>8.1f}")


def score_best(iters: int) -> None:
    sgame = pyspiel.load_game("leduc_poker")
    tree = build_tree(make("leduc"))
    mapping = lockstep(tree, sgame)
    solver = CFRSolver(tree, "dcfr")
    for _ in range(iters):
        solver.iterate()
    mine = solver.average()
    ours = exploitability(tree, mine)
    theirs = os_expl.exploitability(sgame, to_spiel(tree, mapping, sgame, mine))
    print(f"\nleduc dcfr x {iters:,}: our exploitability {ours:.6e}, OpenSpiel's for the same strategy "
          f"{theirs:.6e} (diff {abs(ours - theirs):.1e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kuhn-iters", type=int, default=1000)
    ap.add_argument("--leduc-iters", type=int, default=100)
    ap.add_argument("--score-iters", type=int, default=10000)
    args = ap.parse_args()
    compare("kuhn", args.kuhn_iters, {1, 10, 100, 1000, args.kuhn_iters})
    compare("leduc", args.leduc_iters, {1, 10, 50, 100, args.leduc_iters})
    score_best(args.score_iters)


if __name__ == "__main__":
    main()
