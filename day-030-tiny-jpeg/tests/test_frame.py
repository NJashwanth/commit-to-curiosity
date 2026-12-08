import numpy as np
import pytest

from tjpeg.frame import Component, Frame, block_index, ceil_div, mcu_order


def _frame(w, h, sampling):
    comps = [Component(i + 1, hh, vv, 0) for i, (hh, vv) in enumerate(sampling)]
    f = Frame(w, h, comps)
    f.allocate()
    return f


def test_ceil_div():
    assert [ceil_div(a, 8) for a in (1, 8, 9, 16)] == [1, 1, 2, 2]


def test_420_geometry_for_odd_sizes():
    f = _frame(33, 17, [(2, 2), (1, 1), (1, 1)])
    y, cb, _ = f.components
    assert (f.mcux, f.mcuy) == (3, 2)
    assert (y.width, y.height, y.bw, y.bh) == (33, 17, 5, 3)
    assert (cb.width, cb.height, cb.bw, cb.bh) == (17, 9, 3, 2)
    assert y.coefs.shape == (4, 6, 64) and cb.coefs.shape == (2, 3, 64)


def test_component_lookup():
    f = _frame(8, 8, [(1, 1)])
    assert f.component(1).cid == 1
    with pytest.raises(ValueError):
        f.component(9)


def test_interleaved_order_walks_mcus():
    f = _frame(16, 16, [(2, 2), (1, 1), (1, 1)])
    for k, c in enumerate(f.components):
        c.coefs[..., 0] = np.arange(c.coefs.shape[0] * c.coefs.shape[1]).reshape(c.coefs.shape[:2]) + 100 * k
    blocks, owner, per_mcu = mcu_order(f, f.components)
    assert per_mcu == 6
    assert blocks[:, 0].tolist() == [0, 1, 2, 3, 100, 200]
    assert owner.tolist() == [0, 0, 0, 0, 1, 2]
    idx = block_index(f, f.components)
    assert idx == [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (2, 0, 0)]


def test_single_component_scan_skips_padding_blocks():
    f = _frame(20, 12, [(2, 2), (1, 1), (1, 1)])
    y = f.components[0]
    blocks, owner, per_mcu = mcu_order(f, [y])
    assert per_mcu == 1 and len(blocks) == y.bw * y.bh == 3 * 2
    assert len(block_index(f, [y])) == 6
    assert set(owner.tolist()) == {0}
