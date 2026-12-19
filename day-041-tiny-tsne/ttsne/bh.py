"""Barnes-Hut repulsion on a vectorized space-partitioning tree.

A quadtree (octree in 3-D) groups far-away points: if a cell is small compared
with its distance from y_i (width / distance < theta), its N points act like
one point of mass N at their centre of mass. That turns the O(N^2) repulsion
into roughly O(N log N).

Pointer-chasing trees are slow in Python, so this one is built and walked a
whole level at a time:

* Build: give every point a Morton code (interleaved bits of its grid cell).
  Sorting by that code puts every cell, at every depth, in one contiguous run,
  so each level's cells are just the runs of equal code prefixes. Counts and
  centres of mass come from prefix sums over the sorted points. Points alone in
  a cell stop there; only crowded cells are split further.
* Walk: keep a frontier of (point, cell) pairs. Each round, accept every pair
  that passes the theta test or is a leaf, add its contribution with
  bincount, and replace every other pair by (point, child) pairs. All points
  descend together, so the loop runs once per tree level, not once per node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tree:
    count: np.ndarray  # points under each node
    com: np.ndarray  # centre of mass, (nodes, d)
    width: np.ndarray  # cell side length
    leaf: np.ndarray  # bool
    child_start: np.ndarray  # first child's node id (-1 for leaves)
    child_count: np.ndarray
    depth: np.ndarray
    leaf_of: np.ndarray  # each point's leaf node id

    @property
    def n_nodes(self) -> int:
        return int(self.count.size)

    @property
    def max_depth(self) -> int:
        return int(self.depth.max())


def morton_codes(Y: np.ndarray, bits: int):
    """Interleave the bits of each point's integer cell coordinates."""
    n, d = Y.shape
    lo = Y.min(axis=0)
    span = float((Y.max(axis=0) - lo).max())
    span = span if span > 0 else 1.0
    span *= 1.0 + 1e-9  # keep the maximum strictly inside the last cell
    cells = 1 << bits
    grid = np.floor((Y - lo) / span * cells).astype(np.int64)
    np.clip(grid, 0, cells - 1, out=grid)
    code = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        for k in range(d):
            code |= ((grid[:, k] >> b) & 1) << (b * d + k)
    return code, lo, span


def build_tree(Y: np.ndarray, max_depth: int | None = None) -> Tree:
    Y = np.asarray(Y, dtype=np.float64)
    n, d = Y.shape
    bits = max_depth if max_depth is not None else min(20, 62 // d)
    code, _, span = morton_codes(Y, bits)
    order = np.argsort(code, kind="stable")
    code = code[order]
    Ys = Y[order]
    csum = np.vstack([np.zeros((1, d)), np.cumsum(Ys, axis=0)])

    counts, coms, widths, leaves, depths, parents = [], [], [], [], [], []
    leaf_of_sorted = np.full(n, -1, dtype=np.int64)
    alive = np.arange(n)  # sorted positions still being split
    owner = np.zeros(n, dtype=np.int64)  # node id currently holding each alive point
    next_id = 0
    for level in range(bits + 1):
        if alive.size == 0:
            break
        shift = d * (bits - level)
        pref = code[alive] >> shift
        brk = np.flatnonzero(np.diff(pref)) + 1
        starts = np.concatenate([[0], brk])
        ends = np.concatenate([brk, [alive.size]])
        # alive is sorted and each run is contiguous in the sorted order
        lo_pos, hi_pos = alive[starts], alive[ends - 1] + 1
        cnt = hi_pos - lo_pos
        com = (csum[hi_pos] - csum[lo_pos]) / cnt[:, None]
        is_leaf = (cnt == 1) | (level == bits)
        m = cnt.size
        ids = np.arange(next_id, next_id + m)
        parents.append(owner[alive[starts]] if level > 0 else np.array([-1]))
        counts.append(cnt)
        coms.append(com)
        widths.append(np.full(m, span / (1 << level)))
        leaves.append(is_leaf)
        depths.append(np.full(m, level))
        run_id = np.repeat(ids, ends - starts)
        point_leaf = np.repeat(is_leaf, ends - starts)
        leaf_of_sorted[alive[point_leaf]] = run_id[point_leaf]
        owner[alive] = run_id
        alive = alive[~point_leaf]
        next_id += m

    count = np.concatenate(counts)
    parent = np.concatenate(parents)
    N = count.size
    child_count = np.bincount(parent[1:], minlength=N)
    child_start = np.full(N, -1, dtype=np.int64)
    # children of a node were appended contiguously, in node order, on the next level
    first = np.flatnonzero(np.concatenate([[True], parent[2:] != parent[1:-1]])) + 1
    child_start[parent[first]] = first
    leaf_of = np.empty(n, dtype=np.int64)
    leaf_of[order] = leaf_of_sorted
    return Tree(
        count=count,
        com=np.vstack(coms),
        width=np.concatenate(widths),
        leaf=np.concatenate(leaves),
        child_start=child_start,
        child_count=child_count,
        depth=np.concatenate(depths),
        leaf_of=leaf_of,
    )


def repulsive_bh(Y: np.ndarray, theta: float = 0.5, tree: Tree | None = None, stats: dict | None = None):
    """Barnes-Hut estimate of (sum_j w_ij^2 (y_i - y_j), Z) for a = 1.

    A cell is summarized when width^2 < theta^2 * distance^2, the same test as
    sklearn and the original bhtsne code. With theta = 0 every pair is exact.
    """
    Y = np.asarray(Y, dtype=np.float64)
    n, d = Y.shape
    if tree is None:
        tree = build_tree(Y)
    t2 = theta * theta
    F = np.zeros((n, d))
    zi = np.zeros(n)
    pts = np.arange(n)
    nodes = np.zeros(n, dtype=np.int64)
    interactions = 0
    rounds = 0
    while pts.size:
        rounds += 1
        dy = np.take(Y, pts, axis=0) - np.take(tree.com, nodes, axis=0)
        d2 = np.einsum("ij,ij->i", dy, dy)
        leaf = tree.leaf[nodes]
        acc = leaf | (tree.width[nodes] ** 2 < t2 * d2)
        if acc.any():
            ap, an, ady, ad2 = pts[acc], nodes[acc], dy[acc], d2[acc]
            cnt = tree.count[an] - (tree.leaf_of[ap] == an)
            w = 1.0 / (1.0 + ad2)
            cw = cnt * w
            zi += np.bincount(ap, weights=cw, minlength=n)
            cw2 = cw * w
            for k in range(d):
                F[:, k] += np.bincount(ap, weights=cw2 * ady[:, k], minlength=n)
            interactions += int(acc.sum())
        rej = ~acc
        rp, rn = pts[rej], nodes[rej]
        cc = tree.child_count[rn]
        pts = np.repeat(rp, cc)
        offs = np.arange(cc.sum()) - np.repeat(np.cumsum(cc) - cc, cc)
        nodes = np.repeat(tree.child_start[rn], cc) + offs
    if stats is not None:
        stats["interactions"] = interactions
        stats["rounds"] = rounds
        stats["nodes"] = tree.n_nodes
    return F, float(zi.sum())
