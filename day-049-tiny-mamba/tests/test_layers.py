import numpy as np
import pytest

from tinymamba.autograd import Tensor, gradcheck
from tinymamba.layers import (CausalConv1d, Embedding, Linear, Module, RMSNorm,
                              causal_conv1d, rms_norm)


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_linear_gradcheck(rng):
    lin = Linear(4, 3, rng)
    x = Tensor(rng.normal(size=(2, 5, 4)))
    w = rng.normal(size=(2, 5, 3))
    gradcheck(lambda: (lin(x) * w).sum(), [x, lin.weight, lin.bias])
    nob = Linear(4, 3, rng, bias=False)
    assert nob.bias is None and nob.num_parameters() == 12


def test_embedding_gradcheck(rng):
    emb = Embedding(7, 3, rng)
    idx = np.array([[1, 1, 6], [0, 3, 1]])
    w = rng.normal(size=(2, 3, 3))
    gradcheck(lambda: (emb(idx) * w).sum(), [emb.weight])


def test_rmsnorm_values_and_grad(rng):
    norm = RMSNorm(6)
    norm.weight.data[:] = rng.uniform(0.5, 1.5, 6)
    x = Tensor(rng.normal(size=(3, 4, 6)))
    y = norm(x).data / norm.weight.data
    np.testing.assert_allclose((y ** 2).mean(-1), 1.0, rtol=1e-4)
    w = rng.normal(size=(3, 4, 6))
    gradcheck(lambda: (rms_norm(x, norm.weight) * w).sum(), [x, norm.weight])


def reference_conv(x, w, b):
    bsz, length, d = x.shape
    k = w.shape[1]
    out = np.zeros_like(x)
    for t in range(length):
        for j in range(k):
            s = t - k + 1 + j
            if s >= 0:
                out[:, t] += w[:, j] * x[:, s]
    return out + b


def test_causal_conv_matches_reference_and_grads(rng):
    conv = CausalConv1d(5, 4, rng)
    x = Tensor(rng.normal(size=(2, 7, 5)))
    np.testing.assert_allclose(conv(x).data, reference_conv(x.data, conv.weight.data, conv.bias.data))
    w = rng.normal(size=(2, 7, 5))
    gradcheck(lambda: (conv(x) * w).sum(), [x, conv.weight, conv.bias])
    gradcheck(lambda: (causal_conv1d(x, conv.weight, None) * w).sum(), [x, conv.weight])


def test_causal_conv_is_causal(rng):
    conv = CausalConv1d(3, 4, rng)
    x = rng.normal(size=(1, 10, 3))
    y1 = conv(Tensor(x)).data
    x2 = x.copy()
    x2[:, 6:] += 5.0
    y2 = conv(Tensor(x2)).data
    np.testing.assert_array_equal(y1[:, :6], y2[:, :6])
    assert not np.allclose(y1[:, 6:], y2[:, 6:])


def test_causal_conv_step_matches_full(rng):
    conv = CausalConv1d(3, 4, rng)
    x = rng.normal(size=(2, 9, 3))
    full = conv(Tensor(x)).data
    state = np.zeros((2, 3, 3))
    outs = []
    for t in range(9):
        y, state = conv.step(x[:, t], state)
        outs.append(y)
    np.testing.assert_allclose(np.stack(outs, 1), full, atol=1e-12)


class Tiny(Module):
    def __init__(self, rng):
        self.a = Linear(2, 3, rng)
        self.blocks = [Linear(3, 3, rng), RMSNorm(3)]
        self.scale = Tensor(np.ones(1), requires_grad=True)
        self.const = Tensor(np.ones(1))

    def forward(self, x):
        h = self.a(x)
        for b in self.blocks:
            h = b(h)
        return h * self.scale


def test_module_parameters_and_state(rng):
    m = Tiny(rng)
    names = [n for n, _ in m.named_parameters()]
    assert names == ["a.weight", "a.bias", "blocks.0.weight", "blocks.0.bias", "blocks.1.weight", "scale"]
    assert m.num_parameters() == 6 + 3 + 9 + 3 + 3 + 1
    sd = m.state_dict()
    m2 = Tiny(np.random.default_rng(99))
    m2.load_state_dict(sd)
    x = Tensor(rng.normal(size=(4, 2)))
    np.testing.assert_array_equal(m(x).data, m2(x).data)
    (m(x) ** 2).sum().backward()
    assert all(p.grad is not None for p in m.parameters())
    m.zero_grad()
    assert all(p.grad is None for p in m.parameters())
    with pytest.raises(KeyError):
        m2.load_state_dict({"a.weight": sd["a.weight"]})
    bad = dict(sd)
    bad["scale"] = np.ones(2)
    with pytest.raises(ValueError):
        m2.load_state_dict(bad)
    m.astype(np.float32)
    assert all(p.dtype == np.float32 for p in m.parameters())
