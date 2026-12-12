"""Flatten a game into arrays once, so every solver pass is a few NumPy calls.

Nodes are numbered breadth first, which gives three properties the solvers
rely on: a parent always comes before its children, the children of a node
are contiguous and in legal-action order, and every depth is one contiguous
range of node ids. Strategies live in one flat vector with an entry per
(information set, action) pair, called an "sa" index below.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .games.base import CHANCE

TERMINAL, CHANCE_NODE, DECISION = 0, 1, 2


@dataclass
class Tree:
    game: object
    kind: np.ndarray  # int8: TERMINAL, CHANCE_NODE or DECISION
    player: np.ndarray  # int8: 0, 1 at decisions, -1 otherwise
    parent: np.ndarray  # int64, -1 at the root
    depth: np.ndarray  # int32
    first_child: np.ndarray  # int64, -1 at terminals
    num_children: np.ndarray  # int32
    edge_prob: np.ndarray  # chance probability of the edge into a node, else 1
    edge_sa: np.ndarray  # sa index of the edge into a node if its parent decides, else -1
    edge_owner: np.ndarray  # who chose the edge into a node: 0, 1, or 2 for chance; -1 at root
    utility: np.ndarray  # payoff to player 0 at terminals, else 0
    infoset: np.ndarray  # infoset id at decision nodes, else -1
    keys: list[str]  # infoset id -> key
    key_index: dict[str, int]
    iset_player: np.ndarray  # int8
    iset_offset: np.ndarray  # first sa index of each infoset
    iset_nactions: np.ndarray
    iset_actions: list[list[int]]  # game action ids per infoset
    sa_iset: np.ndarray  # infoset of each sa index
    levels: list[tuple[int, int]]  # [lo, hi) node range for each depth

    @property
    def n_nodes(self) -> int:
        return len(self.kind)

    @property
    def n_infosets(self) -> int:
        return len(self.keys)

    @property
    def n_sa(self) -> int:
        return len(self.sa_iset)

    @property
    def n_terminals(self) -> int:
        return int(np.count_nonzero(self.kind == TERMINAL))

    def infosets_of(self, player: int) -> np.ndarray:
        return np.flatnonzero(self.iset_player == player)

    def action_names(self, iset: int) -> list[str]:
        return [self.game.action_name(a) for a in self.iset_actions[iset]]

    def uniform(self) -> np.ndarray:
        """The strategy that plays every legal action equally often."""
        return 1.0 / self.iset_nactions[self.sa_iset]

    def sa_slice(self, iset: int) -> slice:
        o = int(self.iset_offset[iset])
        return slice(o, o + int(self.iset_nactions[iset]))

    def summary(self) -> dict[str, int]:
        return {
            "nodes": self.n_nodes,
            "terminals": self.n_terminals,
            "infosets": self.n_infosets,
            "infosets_p0": int(np.count_nonzero(self.iset_player == 0)),
            "infosets_p1": int(np.count_nonzero(self.iset_player == 1)),
            "sa_pairs": self.n_sa,
            "depth": len(self.levels),
        }


def build_tree(game) -> Tree:
    """Walk the whole game breadth first and return its flat arrays.

    Raises ``ValueError`` if two histories in one information set disagree on
    the legal actions or sit at different depths (the vectorized best
    response relies on equal depths, which holds for every game here).
    """
    kind: list[int] = []
    player: list[int] = []
    parent: list[int] = []
    depth: list[int] = []
    first_child: list[int] = []
    num_children: list[int] = []
    edge_prob: list[float] = []
    edge_action: list[int] = []
    utility: list[float] = []
    infoset: list[int] = []

    keys: list[str] = []
    key_index: dict[str, int] = {}
    iset_player: list[int] = []
    iset_actions: list[list[int]] = []
    iset_depth: list[int] = []

    queue = deque([(game.initial_state(), -1, 1.0, -1, 0)])
    next_id = 1
    while queue:
        state, par, prob, act, d = queue.popleft()
        parent.append(par)
        depth.append(d)
        edge_prob.append(prob)
        edge_action.append(act)
        if state.is_terminal():
            kind.append(TERMINAL)
            player.append(-1)
            utility.append(float(state.payoff()))
            infoset.append(-1)
            first_child.append(-1)
            num_children.append(0)
            continue
        utility.append(0.0)
        if state.is_chance():
            kind.append(CHANCE_NODE)
            player.append(-1)
            infoset.append(-1)
            outcomes = list(state.chance_outcomes())
            total = sum(p for _, p in outcomes)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(f"chance probabilities sum to {total}")
            children = [(state.child(a), a, p) for a, p in outcomes]
        else:
            kind.append(DECISION)
            p = state.player()
            player.append(p)
            key = state.infoset_key()
            acts = list(state.legal_actions())
            if key in key_index:
                i = key_index[key]
                if iset_actions[i] != acts or iset_player[i] != p:
                    raise ValueError(f"infoset {key!r} has inconsistent actions or player")
                if iset_depth[i] != d:
                    raise ValueError(f"infoset {key!r} spans depths {iset_depth[i]} and {d}")
            else:
                i = len(keys)
                key_index[key] = i
                keys.append(key)
                iset_player.append(p)
                iset_actions.append(acts)
                iset_depth.append(d)
            infoset.append(i)
            children = [(state.child(a), a, 1.0) for a in acts]
        first_child.append(next_id)
        num_children.append(len(children))
        next_id += len(children)
        me = len(kind) - 1
        for child, a, pr in children:
            queue.append((child, me, pr, a, d + 1))

    kind_a = np.asarray(kind, dtype=np.int8)
    player_a = np.asarray(player, dtype=np.int8)
    parent_a = np.asarray(parent, dtype=np.int64)
    infoset_a = np.asarray(infoset, dtype=np.int64)
    nact = np.asarray([len(a) for a in iset_actions], dtype=np.int64)
    offset = np.zeros(len(nact), dtype=np.int64)
    if len(nact):
        offset[1:] = np.cumsum(nact)[:-1]
    sa_iset = np.repeat(np.arange(len(nact), dtype=np.int64), nact)

    n = len(kind)
    edge_sa = np.full(n, -1, dtype=np.int64)
    edge_owner = np.full(n, -1, dtype=np.int8)
    fc = np.asarray(first_child, dtype=np.int64)
    nc = np.asarray(num_children, dtype=np.int32)
    child_ids = np.arange(1, n, dtype=np.int64)
    par_of = parent_a[1:]
    pos = child_ids - fc[par_of]  # index of the child among its siblings
    is_dec = kind_a[par_of] == DECISION
    edge_sa[1:][is_dec] = offset[infoset_a[par_of[is_dec]]] + pos[is_dec]
    edge_owner[1:] = np.where(is_dec, player_a[par_of], 2)

    depth_a = np.asarray(depth, dtype=np.int32)
    levels = []
    for d in range(int(depth_a.max()) + 1):
        ids = np.flatnonzero(depth_a == d)
        lo, hi = int(ids[0]), int(ids[-1]) + 1
        assert hi - lo == len(ids), "breadth-first levels must be contiguous"
        levels.append((lo, hi))

    return Tree(
        game=game,
        kind=kind_a,
        player=player_a,
        parent=parent_a,
        depth=depth_a,
        first_child=fc,
        num_children=nc,
        edge_prob=np.asarray(edge_prob, dtype=np.float64),
        edge_sa=edge_sa,
        edge_owner=edge_owner,
        utility=np.asarray(utility, dtype=np.float64),
        infoset=infoset_a,
        keys=keys,
        key_index=key_index,
        iset_player=np.asarray(iset_player, dtype=np.int8),
        iset_offset=offset,
        iset_nactions=nact,
        iset_actions=iset_actions,
        sa_iset=sa_iset,
        levels=levels,
    )
