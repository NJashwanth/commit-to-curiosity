import numpy as np
import pytest

from tinymamba import autograd as ag
from tinymamba.autograd import Tensor, gradcheck, no_grad


def rand(rng, *shape, low=-1.0, high=1.0):
    return Tensor(rng.uniform(low, high, shape))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def weighted(t: Tensor, rng) -> Tensor:
    """A scalar that depends on every element with a distinct weight."""
    w = rng.normal(size=t.shape)
    return (t * w).sum()


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "maximum"])
def test_binary_ops_broadcast(rng, op):
    a = rand(rng, 3, 4)
    b = rand(rng, 4, low=0.5, high=1.5) if op == "div" else rand(rng, 1, 4)
    w = rng.normal(size=(3, 4))
    fn = getattr(ag, op)
    gradcheck(lambda: (fn(a, b) * w).sum(), [a, b])


@pytest.mark.parametrize("op", ["exp", "expm1", "tanh", "sigmoid", "softplus", "silu", "gelu", "neg"])
def test_unary_ops(rng, op):
    a = rand(rng, 2, 5, low=-3, high=3)
    w = rng.normal(size=a.shape)
    fn = getattr(ag, op)
    gradcheck(lambda: (fn(a) * w).sum(), [a])


def test_log_and_power(rng):
    a = rand(rng, 6, low=0.5, high=2.0)
    w = rng.normal(size=6)
    gradcheck(lambda: (ag.log(a) * w).sum(), [a])
    gradcheck(lambda: ((a ** 1.5) * w).sum(), [a])
    gradcheck(lambda: ((a ** -0.5) * w).sum(), [a])


def test_operators_and_scalars(rng):
    a = rand(rng, 3)
    w = rng.normal(size=3)
    gradcheck(lambda: ((2.0 - a) * 3.0 / (a + 4.0) + 1.0 / (a + 2.0) * w).sum(), [a])
    gradcheck(lambda: ((-a + 1) * w).sum(), [a])


@pytest.mark.parametrize("shapes", [((3, 4), (4, 5)), ((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5)),
                                    ((4,), (4, 5)), ((3, 4), (4,)), ((2, 3, 4), (4,)),
                                    ((4,), (2, 4, 3))])
def test_matmul(rng, shapes):
    a = rand(rng, *shapes[0])
    b = rand(rng, *shapes[1])
    out_shape = (a.data @ b.data).shape
    w = rng.normal(size=out_shape)
    gradcheck(lambda: ((a @ b) * w).sum(), [a, b])


def test_rmatmul_with_array(rng):
    a = rand(rng, 4, 2)
    m = rng.normal(size=(3, 4))
    w = rng.normal(size=(3, 2))
    gradcheck(lambda: ((m @ a) * w).sum(), [a])


def test_reductions(rng):
    a = rand(rng, 2, 3, 4)
    w2 = rng.normal(size=(2, 4))
    w3 = rng.normal(size=(1, 3, 1))
    w4 = rng.normal(size=(2, 3))
    gradcheck(lambda: (a.sum(axis=1) * w2).sum(), [a])
    gradcheck(lambda: (a.sum(axis=(0, 2), keepdims=True) * w3).sum(), [a])
    gradcheck(lambda: (a.mean(axis=-1) * w4).sum(), [a])
    gradcheck(lambda: a.mean(), [a])


def test_shape_ops(rng):
    a = rand(rng, 2, 3, 4)
    w = rng.normal(size=(4, 6))
    gradcheck(lambda: (a.reshape(4, 6) * w).sum(), [a])
    gradcheck(lambda: (a.reshape((6, 4)).T * w).sum(), [a])
    w1 = rng.normal(size=(4, 2, 3))
    w2 = rng.normal(size=(4, 3, 2))
    gradcheck(lambda: (a.transpose(2, 0, 1) * w1).sum(), [a])
    gradcheck(lambda: (ag.swapaxes(a, 0, 2) * w2).sum(), [a])


def test_getitem_basic_and_advanced(rng):
    a = rand(rng, 4, 5)
    gradcheck(lambda: weighted(a[1:3, ::2], np.random.default_rng(1)), [a])
    idx = np.array([0, 2, 2, 3])
    gradcheck(lambda: weighted(a[idx], np.random.default_rng(2)), [a])
    gradcheck(lambda: weighted(a[:, -1], np.random.default_rng(3)), [a])


def test_concat_split_pad(rng):
    a = rand(rng, 2, 3)
    b = rand(rng, 2, 2)
    gradcheck(lambda: weighted(ag.concat([a, b], axis=1), np.random.default_rng(4)), [a, b])
    x = rand(rng, 2, 7)
    parts = lambda: ag.split(x, [2, 4, 1], axis=-1)
    gradcheck(lambda: sum((p * (i + 1.5)).sum() for i, p in enumerate(parts())), [x])
    gradcheck(lambda: weighted(ag.pad_axis(x, 1, 3, 1), np.random.default_rng(5)), [x])


def test_where(rng):
    a = rand(rng, 3, 3)
    b = rand(rng, 3, 3)
    mask = np.tril(np.ones((3, 3), dtype=bool))
    gradcheck(lambda: weighted(ag.where(mask, a, b), np.random.default_rng(6)), [a, b])
    gradcheck(lambda: weighted(ag.where(mask, a, -5.0), np.random.default_rng(7)), [a])


def test_softmax_and_log_softmax(rng):
    a = rand(rng, 3, 5, low=-4, high=4)
    gradcheck(lambda: weighted(ag.softmax(a, -1), np.random.default_rng(8)), [a])
    gradcheck(lambda: weighted(ag.log_softmax(a, 0), np.random.default_rng(9)), [a])
    np.testing.assert_allclose(ag.softmax(a).data.sum(-1), 1.0)
    np.testing.assert_allclose(np.exp(ag.log_softmax(a).data).sum(-1), 1.0)


def test_cross_entropy_matches_log_softmax(rng):
    logits = rand(rng, 2, 3, 6, low=-2, high=2)
    t = rng.integers(0, 6, size=(2, 3))
    ce = ag.cross_entropy(logits, t)
    ls = ag.log_softmax(logits).data
    ref = -np.take_along_axis(ls, t[..., None], -1).mean()
    assert abs(ce.item() - ref) < 1e-12
    gradcheck(lambda: ag.cross_entropy(logits, t), [logits])


def test_embedding_with_repeats(rng):
    w = rand(rng, 5, 3)
    idx = np.array([[0, 4, 4], [1, 0, 2]])
    gradcheck(lambda: weighted(ag.embedding(w, idx), np.random.default_rng(10)), [w])


def test_shared_subexpression_accumulates(rng):
    a = rand(rng, 4)
    b = a * a
    c = b + b * a  # a used three ways
    w = rng.normal(size=4)
    gradcheck(lambda: ((lambda b: b + b * a)(a * a) * w).sum(), [a])
    (c * w).sum().backward()
    np.testing.assert_allclose(a.grad, w * (2 * a.data + 3 * a.data ** 2))


def test_grad_accumulates_across_calls(rng):
    a = rand(rng, 3)
    a.requires_grad = True
    (a * 2).sum().backward()
    (a * 3).sum().backward()
    np.testing.assert_allclose(a.grad, 5.0)
    a.zero_grad()
    assert a.grad is None


def test_no_grad_builds_no_graph(rng):
    a = rand(rng, 3)
    a.requires_grad = True
    with no_grad():
        assert not ag.grad_enabled()
        b = a * 2
    assert ag.grad_enabled()
    assert b._backward is None and b._parents == ()


def test_backward_needs_scalar(rng):
    a = rand(rng, 3)
    a.requires_grad = True
    with pytest.raises(ValueError):
        (a * 2).backward()
    (a * 2).backward(np.ones(3))
    np.testing.assert_allclose(a.grad, 2.0)


def test_gradcheck_catches_wrong_gradient(rng):
    a = rand(rng, 3)

    def bad():
        d = a.data
        return ag._make(np.asarray((d ** 2).sum()), (a,), lambda g: (g * d,), "bad")
    with pytest.raises(AssertionError):
        gradcheck(bad, [a])


def test_tensor_helpers(rng):
    t = Tensor([1, 2, 3])
    assert t.dtype == np.float64 and t.shape == (3,) and t.ndim == 1 and t.size == 3
    assert len(t) == 3 and "Tensor" in repr(t)
    assert Tensor(t).data is t.data or np.array_equal(Tensor(t).data, t.data)
    assert t.detach()._backward is None
    assert Tensor(np.array(2.5)).item() == 2.5
    assert isinstance(t.numpy(), np.ndarray)
    assert ag.as_tensor(t) is t and isinstance(ag.as_tensor([1.0]), Tensor)
    np.testing.assert_allclose(t.exp().log().data, t.data)


def test_unbroadcast():
    g = np.ones((2, 3, 4))
    assert ag.unbroadcast(g, (4,)).tolist() == [6.0] * 4
    assert ag.unbroadcast(g, (3, 1)).shape == (3, 1)
    assert ag.unbroadcast(g, (2, 3, 4)) is g
