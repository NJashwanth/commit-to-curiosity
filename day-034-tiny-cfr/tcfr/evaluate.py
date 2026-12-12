"""Exact evaluation on the flat tree: reach, values, best responses.

Everything here is a forward pass (reach probabilities, root to leaves, one
depth at a time) or a backward pass (values, leaves to root). Values are
always payoffs to player 0; player 1's are the negation.
"""

from __future__ import annotations

import numpy as np

from .tree import CHANCE_NODE, DECISION, TERMINAL, Tree


class Plan:
    """Index arrays for one tree, computed once and reused by every pass."""

    def __init__(self, tree: Tree):
        self.tree = tree
        t = tree
        self.levels = t.levels
        # For each depth d >= 1: the nonterminal parents at depth d-1 and
        # where their children start inside level d.
        self.parents: list[np.ndarray] = []
        self.starts: list[np.ndarray] = []
        for d in range(1, len(t.levels)):
            plo, phi = t.levels[d - 1]
            lo, _ = t.levels[d]
            ids = np.arange(plo, phi)
            ids = ids[t.kind[ids] != TERMINAL]
            self.parents.append(ids)
            self.starts.append(t.first_child[ids] - lo)
        child = np.arange(1, t.n_nodes)
        self.edge_parent = t.parent  # alias
        # Edges chosen by each player: child ids, their parents and sa index.
        self.p_child = []
        self.p_parent = []
        self.p_sa = []
        for p in (0, 1):
            c = child[t.edge_owner[1:] == p]
            self.p_child.append(c)
            self.p_parent.append(t.parent[c])
            self.p_sa.append(t.edge_sa[c])
        self.chance_child = child[t.edge_owner[1:] == 2]
        # Padded (infoset, action) layout for segmented argmax.
        self.max_actions = int(t.iset_nactions.max()) if t.n_infosets else 0
        self.sa_col = np.arange(t.n_sa) - t.iset_offset[t.sa_iset]
        # Decision nodes per depth, split by player, for the best response.
        self.dec_by_level: list[list[np.ndarray]] = []
        for lo, hi in t.levels:
            ids = np.arange(lo, hi)
            self.dec_by_level.append([ids[(t.kind[ids] == DECISION) & (t.player[ids] == p)] for p in (0, 1)])

    def edge_weights(self, strategy: np.ndarray) -> np.ndarray:
        """Probability of the edge into each node: sigma or chance."""
        t = self.tree
        w = t.edge_prob.copy()
        dec = t.edge_sa >= 0
        w[dec] = strategy[t.edge_sa[dec]]
        return w

    def reach(self, strategy: np.ndarray) -> np.ndarray:
        """Rows: player 0's, player 1's and chance's reach of every node."""
        t = self.tree
        w = self.edge_weights(strategy)
        r = np.ones((3, t.n_nodes))
        for d in range(1, len(t.levels)):
            lo, hi = t.levels[d]
            r[:, lo:hi] = r[:, t.parent[lo:hi]]
            own = t.edge_owner[lo:hi].astype(np.int64)
            r[own, np.arange(lo, hi)] *= w[lo:hi]
        return r

    def values(self, strategy: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """Expected payoff to player 0 at every node under ``strategy``."""
        t = self.tree
        w = self.edge_weights(strategy) if weights is None else weights
        v = t.utility.copy()
        for d in range(len(t.levels) - 1, 0, -1):
            lo, hi = t.levels[d]
            contrib = v[lo:hi] * w[lo:hi]
            v[self.parents[d - 1]] = np.add.reduceat(contrib, self.starts[d - 1])
        return v

    def best_response(self, strategy: np.ndarray, player: int) -> tuple[float, np.ndarray]:
        """Value to ``player`` of a best response to the other player's part of
        ``strategy``, and the pure best-response strategy for ``player`` (the
        other player's entries are copied from ``strategy``)."""
        t = self.tree
        sign = 1.0 if player == 0 else -1.0
        w = self.edge_weights(strategy)
        r = self.reach(strategy)
        cf = r[1 - player] * r[2]  # opponent and chance reach
        v = sign * t.utility  # values to `player`
        br = strategy.copy()
        mine = t.iset_player == player
        br[mine[t.sa_iset]] = 0.0
        for d in range(len(t.levels) - 1, -1, -1):
            lo, hi = t.levels[d]
            if d + 1 < len(t.levels):
                clo, chi = t.levels[d + 1]
                parents = self.parents[d]
                contrib = v[clo:chi] * w[clo:chi]
                v[parents] = np.add.reduceat(contrib, self.starts[d])
            nodes = self.dec_by_level[d][player]
            if len(nodes) == 0:
                continue
            # Q(I, a) = sum over h in I of cf(h) * v(child(h, a)).
            nact = t.num_children[nodes]
            rep_nodes = np.repeat(nodes, nact)
            within = np.arange(len(rep_nodes)) - np.repeat(np.cumsum(nact) - nact, nact)
            kids = t.first_child[rep_nodes] + within
            sa = t.edge_sa[kids]
            q = np.bincount(sa, weights=cf[rep_nodes] * v[kids], minlength=t.n_sa)
            isets = np.unique(t.infoset[nodes])
            pad = np.full((len(isets), self.max_actions), -np.inf)
            local = np.searchsorted(isets, t.sa_iset[sa])
            pad[local, self.sa_col[sa]] = q[sa]
            best = np.argmax(pad, axis=1)  # first maximum on ties
            br[t.iset_offset[isets] + best] = 1.0
            best_of_node = best[np.searchsorted(isets, t.infoset[nodes])]
            v[nodes] = v[t.first_child[nodes] + best_of_node]
        return float(v[0]), br


def expected_value(tree: Tree, strategy: np.ndarray, plan: Plan | None = None) -> float:
    """Expected payoff to player 0 when both players follow ``strategy``."""
    plan = plan or Plan(tree)
    return float(plan.values(strategy)[0])


def nash_conv(tree: Tree, strategy: np.ndarray, plan: Plan | None = None) -> float:
    """Sum over players of what a best response gains: 0 exactly at a Nash
    equilibrium. Same definition as OpenSpiel's ``nash_conv``."""
    plan = plan or Plan(tree)
    b0, _ = plan.best_response(strategy, 0)
    b1, _ = plan.best_response(strategy, 1)
    return b0 + b1


def exploitability(tree: Tree, strategy: np.ndarray, plan: Plan | None = None) -> float:
    """NashConv / 2: how much the average player loses to a best response."""
    return nash_conv(tree, strategy, plan) / 2.0


def regret_matching(tree: Tree, regrets: np.ndarray) -> np.ndarray:
    """Play each action in proportion to its positive regret, uniform if none."""
    pos = np.maximum(regrets, 0.0)
    sums = np.add.reduceat(pos, tree.iset_offset) if tree.n_sa else pos
    s = sums[tree.sa_iset]
    out = np.empty_like(pos)
    np.divide(pos, s, out=out, where=s > 0)
    zero = s <= 0
    out[zero] = 1.0 / tree.iset_nactions[tree.sa_iset[zero]]
    return out


def normalize(tree: Tree, totals: np.ndarray) -> np.ndarray:
    """Turn per-action totals into a strategy, uniform where all are zero."""
    sums = np.add.reduceat(totals, tree.iset_offset)[tree.sa_iset]
    out = np.empty_like(totals, dtype=np.float64)
    np.divide(totals, sums, out=out, where=sums > 0)
    zero = sums <= 0
    out[zero] = 1.0 / tree.iset_nactions[tree.sa_iset[zero]]
    return out
