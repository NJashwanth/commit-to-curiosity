"""Kuhn poker's known equilibria, to check a solver against theory.

Kuhn (1950) showed player 0's equilibrium strategies form a one-parameter
family. With alpha in [0, 1/3] = how often player 0 bets a jack:

* player 0 bets Q never and K with 3 * alpha, and after check-bet calls with
  J never, Q with alpha + 1/3 and K always;
* player 1 calls a bet with J never, Q 1/3 and K always, and after a check
  bets J 1/3, Q never and K always.

Every equilibrium is worth -1/18 to player 0.
"""

from __future__ import annotations

import numpy as np

from .tree import Tree

GAME_VALUE = -1.0 / 18.0


def family(alpha: float) -> dict[str, float]:
    """Probability of action 1 (bet or call) at each infoset for this alpha."""
    return {
        "J:": alpha, "Q:": 0.0, "K:": 3 * alpha,
        "J:pb": 0.0, "Q:pb": alpha + 1 / 3, "K:pb": 1.0,
        "J:b": 0.0, "Q:b": 1 / 3, "K:b": 1.0,
        "J:p": 1 / 3, "Q:p": 0.0, "K:p": 1.0,
    }


def check(tree: Tree, strategy: np.ndarray) -> dict:
    """Read alpha off player 0's jack, then compare every infoset with the
    family member it implies."""
    if tree.game.name != "kuhn":
        raise ValueError("this check is only for Kuhn poker")
    bet = {k: float(strategy[tree.sa_slice(i)][1]) for i, k in enumerate(tree.keys)}
    alpha = bet["J:"]
    expect = family(min(max(alpha, 0.0), 1 / 3))
    rows = [(k, bet[k], expect[k], abs(bet[k] - expect[k])) for k in expect]
    return {"alpha": alpha, "rows": rows, "max_error": max(r[3] for r in rows),
            "in_range": 0.0 <= alpha <= 1 / 3 + 1e-9}
