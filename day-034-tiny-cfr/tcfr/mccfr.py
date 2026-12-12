"""Monte Carlo CFR (Lanctot et al., 2009): sample, don't sweep.

Full-width CFR touches every node on every iteration. MCCFR touches a sampled
part of the tree and reweights so the regret updates are unbiased:

* **external sampling** samples chance and the opponent's actions, and
  explores every action of the player being updated. The average strategy is
  updated at the opponent's nodes with its current strategy ("simple"
  averaging, as in OpenSpiel).
* **outcome sampling** samples one terminal history per update. The updating
  player samples from an epsilon-mix of its strategy and uniform so every
  action keeps being tried, and values are divided by the sampling
  probability.

Both walk the flat tree with plain Python lists (one recursion per sample is
too irregular for NumPy) and count node visits, the fair cost measure when
comparing with full-width CFR.
"""

from __future__ import annotations

import random
import sys
import time

import numpy as np

from .cfr import Checkpoint, History
from .evaluate import Plan, exploitability, normalize
from .tree import CHANCE_NODE, TERMINAL, Tree

SCHEMES = ("external", "outcome")


class MCCFR:
    def __init__(self, tree: Tree, scheme: str = "external", seed: int = 0,
                 epsilon: float = 0.6, plan: Plan | None = None):
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        self.tree = tree
        self.plan = plan or Plan(tree)
        self.scheme = scheme
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.iteration = 0
        self.visits = 0
        self.kind = tree.kind.tolist()
        self.player = tree.player.tolist()
        self.first = tree.first_child.tolist()
        self.nkids = tree.num_children.tolist()
        self.prob = tree.edge_prob.tolist()
        self.util = tree.utility.tolist()
        self.iset = tree.infoset.tolist()
        self.offset = tree.iset_offset.tolist()
        self.nact = tree.iset_nactions.tolist()
        self.regrets = [0.0] * tree.n_sa
        self.totals = [0.0] * tree.n_sa
        depth = len(tree.levels) + 10
        if sys.getrecursionlimit() < 1000 + depth:  # pragma: no cover
            sys.setrecursionlimit(1000 + depth)

    @property
    def name(self) -> str:
        return "mccfr-es" if self.scheme == "external" else "mccfr-os"

    def _policy(self, i: int) -> list[float]:
        o, n = self.offset[i], self.nact[i]
        pos = [r if r > 0.0 else 0.0 for r in self.regrets[o:o + n]]
        s = sum(pos)
        if s > 0.0:
            return [x / s for x in pos]
        return [1.0 / n] * n

    def _sample(self, probs: list[float]) -> int:
        x = self.rng.random()
        acc = 0.0
        for k, p in enumerate(probs):
            acc += p
            if x < acc:
                return k
        return len(probs) - 1  # rounding

    def _chance_probs(self, node: int) -> list[float]:
        f = self.first[node]
        return self.prob[f:f + self.nkids[node]]

    # External sampling -------------------------------------------------
    def _external(self, node: int, p: int) -> float:
        self.visits += 1
        k = self.kind[node]
        if k == TERMINAL:
            u = self.util[node]
            return u if p == 0 else -u
        if k == CHANCE_NODE:
            return self._external(self.first[node] + self._sample(self._chance_probs(node)), p)
        i = self.iset[node]
        pol = self._policy(i)
        o = self.offset[i]
        if self.player[node] != p:
            for a, pr in enumerate(pol):
                self.totals[o + a] += pr
            return self._external(self.first[node] + self._sample(pol), p)
        f = self.first[node]
        vals = [self._external(f + a, p) for a in range(len(pol))]
        v = sum(pr * x for pr, x in zip(pol, vals))
        for a, x in enumerate(vals):
            self.regrets[o + a] += x - v
        return v

    # Outcome sampling --------------------------------------------------
    def _outcome(self, node: int, p: int, my: float, opp: float, sample: float) -> float:
        self.visits += 1
        k = self.kind[node]
        if k == TERMINAL:
            u = self.util[node]
            return u if p == 0 else -u
        if k == CHANCE_NODE:
            probs = self._chance_probs(node)
            a = self._sample(probs)
            return self._outcome(self.first[node] + a, p, my, opp * probs[a], sample * probs[a])
        i = self.iset[node]
        pol = self._policy(i)
        n = len(pol)
        mine = self.player[node] == p
        if mine:
            e = self.epsilon
            behave = [e / n + (1.0 - e) * x for x in pol]
        else:
            behave = pol
        a = self._sample(behave)
        if mine:
            child = self._outcome(self.first[node] + a, p, my * pol[a], opp, sample * behave[a])
        else:
            child = self._outcome(self.first[node] + a, p, my, opp * pol[a], sample * behave[a])
        # Unsampled actions get 0, the sampled one its importance-weighted value.
        est = child / behave[a]
        v = pol[a] * est
        if mine:
            o = self.offset[i]
            w = opp / sample
            for b in range(n):
                q = est if b == a else 0.0
                self.regrets[o + b] += (q - v) * w
                self.totals[o + b] += my * pol[b] / sample
        return v

    def iterate(self) -> None:
        self.iteration += 1
        for p in (0, 1):
            if self.scheme == "external":
                self._external(0, p)
            else:
                self._outcome(0, p, 1.0, 1.0, 1.0)

    def average(self) -> np.ndarray:
        return normalize(self.tree, np.asarray(self.totals))

    def current(self) -> np.ndarray:
        out = np.empty(self.tree.n_sa)
        for i in range(self.tree.n_infosets):
            out[self.tree.sa_slice(i)] = self._policy(i)
        return out

    def run(self, iterations: int, every: int = 0, callback=None, at=None) -> History:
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
