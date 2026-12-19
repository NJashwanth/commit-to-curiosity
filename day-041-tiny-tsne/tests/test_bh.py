import numpy as np
import pytest

from ttsne.bh import build_tree, morton_codes, repulsive_bh
from ttsne.gradient import repulsive_exact


def test_morton_interleaves_bits():
    Y = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    code, lo, span = morton_codes(Y, 1)
    assert list(code) == [0, 1, 2, 3]
    assert np.array_equal(lo, [0, 0])


def test_tree_invariants(rng):
    Y = rng.normal(size=(400, 2))
    t = build_tree(Y)
    assert t.count[0] == 400
    assert np.allclose(t.com[0], Y.mean(0))
    internal = np.flatnonzero(~t.leaf)
    for node in internal:
        kids = np.arange(t.child_start[node], t.child_start[node] + t.child_count[node])
        assert 1 <= kids.size <= 4
        assert t.count[kids].sum() == t.count[node]
        assert np.allclose((t.com[kids] * t.count[kids, None]).sum(0) / t.count[node], t.com[node])
        assert np.all(t.depth[kids] == t.depth[node] + 1)
        assert np.allclose(t.width[kids], t.width[node] / 2)
    assert np.all(t.child_start[t.leaf] == -1)
    # every point's leaf holds it alone, and is a leaf
    assert np.all(t.leaf[t.leaf_of])
    assert np.all(t.count[t.leaf_of] == 1)
    assert np.allclose(t.com[t.leaf_of], Y)


def test_duplicates_share_a_deepest_leaf(rng):
    Y = rng.normal(size=(50, 2))
    Y[10:15] = Y[3]
    t = build_tree(Y, max_depth=12)
    leaf = t.leaf_of[3]
    assert t.count[leaf] == 6 and t.depth[leaf] == 12
    assert np.all(t.leaf_of[10:15] == leaf)
    F, Z = repulsive_bh(Y, 0.0, tree=t)
    F0, Z0 = repulsive_exact(Y)
    assert np.allclose(F, F0) and Z == pytest.approx(Z0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_theta_zero_is_exact(rng, dim):
    Y = rng.normal(size=(300, dim)) * 5
    F, Z = repulsive_bh(Y, 0.0)
    F0, Z0 = repulsive_exact(Y)
    assert np.allclose(F, F0, rtol=1e-10, atol=1e-13)
    assert Z == pytest.approx(Z0, rel=1e-12)


def test_error_and_work_shrink_with_theta(rng):
    Y = rng.normal(size=(2000, 2)) * 10
    F0, Z0 = repulsive_exact(Y)
    errs, work = [], []
    for th in (0.2, 0.5, 1.0):
        st = {}
        F, Z = repulsive_bh(Y, th, stats=st)
        errs.append(np.linalg.norm(F - F0) / np.linalg.norm(F0))
        work.append(st["interactions"])
    assert errs[0] < errs[1] < errs[2] < 0.2
    assert errs[1] < 0.05
    assert work[0] > work[1] > work[2]
    assert work[1] < 2000 * 1999 / 4


def test_single_cluster_of_identical_points():
    Y = np.zeros((5, 2))
    F, Z = repulsive_bh(Y, 0.5)
    assert np.allclose(F, 0) and Z == pytest.approx(20.0)
