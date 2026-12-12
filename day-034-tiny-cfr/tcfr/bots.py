"""Simple fixed opponents, and exact head-to-head results.

Each bot is a rule of thumb turned into a full strategy over the tree, so a
match is an exact expected value over every deal and every line, not a noisy
sample of hands.
"""

from __future__ import annotations

import numpy as np

from .evaluate import Plan
from .strategy import combine, from_function
from .tree import Tree

BOTS = ("random", "caller", "raiser", "honest")


def _parse(game_name: str, key: str):
    """(my rank, board rank or None, betting in this round, facing a bet)."""
    if game_name == "kuhn":
        card, hist = key.split(":")
        return "JQK".index(card), None, hist, hist.endswith("b")
    card, board, hist = key.split(":")
    rnd = hist.split("/")[-1]
    return card[0], (None if board == "-" else board[0]), rnd, rnd.endswith("r")


def bot(tree: Tree, name: str) -> np.ndarray:
    """The strategy for one of ``BOTS`` in this game (Kuhn or Leduc)."""
    game = tree.game.name
    if name == "random":
        return tree.uniform()
    if name not in BOTS:
        raise ValueError(f"unknown bot {name!r}; try {', '.join(BOTS)}")
    if not (game == "kuhn" or game.startswith("leduc")):
        raise ValueError(f"bot {name!r} only plays Kuhn and Leduc")
    order = "JQK" if game == "kuhn" else _rank_order(tree)

    def rule(key: str, names: list[str]) -> list[float]:
        rank, board, _, facing = _parse(game, key)
        if game == "kuhn":
            if name == "caller":
                want = "b" if facing else "p"
            elif name == "raiser":
                want = "b"
            else:  # honest: bet or call with K, check or call with Q, give up with J
                want = {0: "p", 1: "b" if facing else "p", 2: "b"}[rank]
            return [1.0 if n == want else 0.0 for n in names]
        if name == "caller":
            want = "c"
        elif name == "raiser":
            want = "r" if "r" in names else "c"
        else:
            strength = order.index(rank) / max(len(order) - 1, 1)
            paired = board is not None and board == rank
            if paired or strength == 1.0:
                want = "r" if "r" in names else "c"
            elif strength >= 0.5 or not facing:
                want = "c"
            else:
                want = "f"
        return [1.0 if n == want else 0.0 for n in names]

    return from_function(tree, rule)


def _rank_order(tree: Tree) -> str:
    cfg = tree.game.cfg
    return "".join(cfg.card_name(r * cfg.suits)[0] for r in range(cfg.ranks))


def head_to_head(tree: Tree, a: np.ndarray, b: np.ndarray, plan: Plan | None = None) -> float:
    """Expected winnings per hand of ``a`` against ``b``, averaged over seats."""
    plan = plan or Plan(tree)
    a_first = plan.values(combine(tree, a, b))[0]
    b_first = plan.values(combine(tree, b, a))[0]
    return float(a_first - b_first) / 2.0


def best_response_win(tree: Tree, a: np.ndarray, plan: Plan | None = None) -> float:
    """What a best response wins per hand against ``a``, averaged over seats
    (this is exactly ``a``'s exploitability)."""
    plan = plan or Plan(tree)
    return (plan.best_response(a, 0)[0] + plan.best_response(a, 1)[0]) / 2.0
