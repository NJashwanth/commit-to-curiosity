"""Full-width CFR and its modern variants on the flat tree.

One iteration is, for each player in turn (alternating updates) or for both
at once (simultaneous updates):

1. a forward pass for reach probabilities under the current strategy,
2. a backward pass for node values,
3. counterfactual regrets r(I, a) = sum over h in I of
   cf_reach(h) * (v(h a) - v(h)) from the acting player's point of view,
   added into the cumulative regrets with one ``bincount``,
4. the player's own reach times the strategy added into the average.

Variants differ only in how cumulative regrets and average weights evolve:

=========  ===========================  =====================================
variant    regrets after iteration t    weight of iteration t in the average
=========  ===========================  =====================================
cfr        kept as is                   1
cfr+       negatives reset to 0         t
lcfr       all scaled by t / (t + 1)    t
dcfr       positives x t^a/(t^a + 1),   t^g      (a = 1.5, b = 0, g = 2)
           negatives x t^b/(t^b + 1)
=========  ===========================  =====================================

These match OpenSpiel's CFRSolver, CFRPlusSolver, LCFRSolver and DCFRSolver
update for update (see scripts/oracle.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .evaluate import Plan, exploitability, normalize, regret_matching
from .tree import Tree

VARIANTS = ("cfr", "cfr+", "lcfr", "dcfr")


@dataclass
class Checkpoint:
    iteration: int
    exploitability: float
    seconds: float
    value: float
    visits: int = 0


@dataclass
class History:
    algo: str
    points: list[Checkpoint] = field(default_factory=list)

    @property
    def last(self) -> Checkpoint:
        return self.points[-1]


class CFRSolver:
    def __init__(self, tree: Tree, variant: str = "cfr", alternating: bool = True,
                 alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0,
                 plan: Plan | None = None):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.tree = tree
        self.plan = plan or Plan(tree)
        self.variant = variant
        self.alternating = alternating
        if variant == "lcfr":
            alpha, beta, gamma = 1.0, 1.0, 1.0
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.regrets = np.zeros(tree.n_sa)
        self.totals = np.zeros(tree.n_sa)
        self.current = tree.uniform()
        self.iteration = 0
        self._player_sa = [(tree.iset_player == p)[tree.sa_iset] for p in (0, 1)]

    @property
    def visits(self) -> int:
        """Node visits so far: each traversal touches every node once."""
        return self.iteration * self.tree.n_nodes * (2 if self.alternating else 1)

    @property
    def name(self) -> str:
        return self.variant + ("" if self.alternating else " (simultaneous)")

    def _avg_weight(self) -> float:
        t = self.iteration
        if self.variant == "cfr":
            return 1.0
        if self.variant == "cfr+":
            return float(t)
        return float(t) ** self.gamma

    def _accumulate(self, players: tuple[int, ...]) -> None:
        t = self.tree
        plan = self.plan
        sigma = self.current
        w = plan.edge_weights(sigma)
        reach = plan.reach(sigma)
        v = plan.values(sigma, w)
        weight = self._avg_weight()
        for p in players:
            sign = 1.0 if p == 0 else -1.0
            child, parent, sa = plan.p_child[p], plan.p_parent[p], plan.p_sa[p]
            cf = reach[1 - p, parent] * reach[2, parent]
            self.regrets += np.bincount(sa, weights=cf * sign * (v[child] - v[parent]), minlength=t.n_sa)
            self.totals += np.bincount(sa, weights=weight * reach[p, parent] * sigma[sa], minlength=t.n_sa)

    def _discount(self, players: tuple[int, ...]) -> None:
        mask = np.zeros(self.tree.n_sa, dtype=bool)
        for p in players:
            mask |= self._player_sa[p]
        r = self.regrets
        if self.variant == "cfr+":
            r[mask] = np.maximum(r[mask], 0.0)
        elif self.variant in ("lcfr", "dcfr"):
            t = float(self.iteration)
            pos = t**self.alpha / (t**self.alpha + 1.0)
            neg = t**self.beta / (t**self.beta + 1.0)
            r[mask] *= np.where(r[mask] >= 0, pos, neg)

    def iterate(self) -> None:
        self.iteration += 1
        groups = ((0,), (1,)) if self.alternating else ((0, 1),)
        for players in groups:
            self._accumulate(players)
            self._discount(players)
            self.current = regret_matching(self.tree, self.regrets)

    def average(self) -> np.ndarray:
        return normalize(self.tree, self.totals)

    def run(self, iterations: int, every: int = 0, callback=None, at=None) -> History:
        """Iterate, recording the average strategy's exploitability at
        checkpoints: every ``every`` iterations, at each iteration in ``at``,
        and at the end."""
        hist = History(self.name)
        elapsed = 0.0
        start = self.iteration
        marks = set(at or ())
        for k in range(1, iterations + 1):
            t0 = time.perf_counter()
            self.iterate()
            elapsed += time.perf_counter() - t0
            if (every and k % every == 0) or k in marks or k == iterations:
                avg = self.average()
                cp = Checkpoint(start + k, exploitability(self.tree, avg, self.plan), elapsed,
                                float(self.plan.values(avg)[0]), self.visits)
                hist.points.append(cp)
                if callback:
                    callback(cp)
        return hist


def log_checkpoints(iterations: int, per_decade: int = 6) -> list[int]:
    """About ``per_decade`` log-spaced iteration counts from 1 to ``iterations``."""
    n = max(2, int(np.log10(max(iterations, 10)) * per_decade) + 1)
    pts = np.unique(np.round(np.logspace(0, np.log10(iterations), n)).astype(int))
    return [int(x) for x in pts if x >= 1]


def solve(tree: Tree, variant: str = "cfr+", iterations: int = 1000, **kw) -> tuple[np.ndarray, CFRSolver]:
    solver = CFRSolver(tree, variant, **kw)
    for _ in range(iterations):
        solver.iterate()
    return solver.average(), solver
