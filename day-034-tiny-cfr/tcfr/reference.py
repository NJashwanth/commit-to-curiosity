"""Slow, obvious recursive versions used as test oracles.

These walk the game objects directly with dictionaries keyed by infoset
strings, the way CFR is usually written in a tutorial. The vectorized code in
``evaluate`` and ``cfr`` must agree with them.
"""

from __future__ import annotations

from collections import defaultdict


def _policy(strategy: dict[str, list[float]], state) -> list[float]:
    key = state.infoset_key()
    if key in strategy:
        return strategy[key]
    n = len(state.legal_actions())
    return [1.0 / n] * n


def expected_value(game, strategy: dict[str, list[float]]) -> float:
    def go(s) -> float:
        if s.is_terminal():
            return s.payoff()
        if s.is_chance():
            return sum(p * go(s.child(a)) for a, p in s.chance_outcomes())
        pol = _policy(strategy, s)
        return sum(pr * go(s.child(a)) for a, pr in zip(s.legal_actions(), pol))

    return go(game.initial_state())


def best_response_value(game, strategy: dict[str, list[float]], player: int) -> float:
    """Value to ``player`` of a best response, by memoized recursion over infosets."""
    sign = 1.0 if player == 0 else -1.0
    members: dict[str, list] = defaultdict(list)

    def collect(s, cf: float) -> None:
        if s.is_terminal():
            return
        if s.is_chance():
            for a, p in s.chance_outcomes():
                collect(s.child(a), cf * p)
            return
        if s.player() == player:
            members[s.infoset_key()].append((s, cf))
            for a in s.legal_actions():
                collect(s.child(a), cf)
        else:
            for a, pr in zip(s.legal_actions(), _policy(strategy, s)):
                collect(s.child(a), cf * pr)

    collect(game.initial_state(), 1.0)
    best: dict[str, int] = {}

    def value(s) -> float:
        if s.is_terminal():
            return sign * s.payoff()
        if s.is_chance():
            return sum(p * value(s.child(a)) for a, p in s.chance_outcomes())
        acts = s.legal_actions()
        if s.player() != player:
            return sum(pr * value(s.child(a)) for a, pr in zip(acts, _policy(strategy, s)))
        key = s.infoset_key()
        if key not in best:
            q = [sum(cf * value(h.child(a)) for h, cf in members[key]) for a in acts]
            best[key] = max(range(len(acts)), key=lambda i: q[i])
        return value(s.child(acts[best[key]]))

    return value(game.initial_state())


def exploitability(game, strategy: dict[str, list[float]]) -> float:
    return (best_response_value(game, strategy, 0) + best_response_value(game, strategy, 1)) / 2


class ReferenceCFR:
    """Vanilla CFR exactly as OpenSpiel's CFRSolver does it, on dictionaries.

    ``alternating=True`` updates player 0, recomputes its strategy, then
    updates player 1. ``plus=True`` gives CFR+ (regret matching+ and linear
    averaging weights).
    """

    def __init__(self, game, alternating: bool = True, plus: bool = False):
        self.game = game
        self.alternating = alternating
        self.plus = plus
        self.regret: dict[str, list[float]] = {}
        self.total: dict[str, list[float]] = {}
        self.current: dict[str, list[float]] = {}
        self.iteration = 0

    def _ensure(self, s) -> str:
        key = s.infoset_key()
        if key not in self.regret:
            n = len(s.legal_actions())
            self.regret[key] = [0.0] * n
            self.total[key] = [0.0] * n
            self.current[key] = [1.0 / n] * n
        return key

    def _walk(self, s, reach: list[float], update: int | None) -> float:
        if s.is_terminal():
            return s.payoff()
        if s.is_chance():
            out = 0.0
            for a, p in s.chance_outcomes():
                r = reach.copy()
                r[2] *= p
                out += p * self._walk(s.child(a), r, update)
            return out
        key = self._ensure(s)
        p = s.player()
        pol = self.current[key]
        kids = []
        v = 0.0
        for i, a in enumerate(s.legal_actions()):
            r = reach.copy()
            r[p] *= pol[i]
            cv = self._walk(s.child(a), r, update)
            kids.append(cv)
            v += pol[i] * cv
        if update is None or update == p:
            sign = 1.0 if p == 0 else -1.0
            cf = reach[1 - p] * reach[2]
            weight = self.iteration if self.plus else 1.0
            for i in range(len(kids)):
                self.regret[key][i] += cf * sign * (kids[i] - v)
                self.total[key][i] += weight * reach[p] * pol[i]
        return v

    def _rematch(self) -> None:
        for key, reg in self.regret.items():
            if self.plus:
                reg[:] = [max(x, 0.0) for x in reg]
            pos = [max(x, 0.0) for x in reg]
            s = sum(pos)
            self.current[key] = [x / s for x in pos] if s > 0 else [1.0 / len(reg)] * len(reg)

    def iterate(self) -> None:
        self.iteration += 1
        root = self.game.initial_state()
        if self.alternating:
            for p in (0, 1):
                self._walk(root, [1.0, 1.0, 1.0], p)
                self._rematch()
        else:
            self._walk(root, [1.0, 1.0, 1.0], None)
            self._rematch()

    def average(self) -> dict[str, list[float]]:
        out = {}
        for key, tot in self.total.items():
            s = sum(tot)
            out[key] = [x / s for x in tot] if s > 0 else [1.0 / len(tot)] * len(tot)
        return out
