import numpy as np
import pytest

from tinymamba import ssm
from tinymamba.autograd import Tensor, gradcheck, softplus


@pytest.fixture
def rng():
    return np.random.default_rng(2)


def make_inputs(rng, bsz=2, length=7, d=3, n=4, dtype=np.float64):
    x = Tensor(rng.normal(size=(bsz, length, d)).astype(dtype))
    delta = Tensor(softplus(Tensor(rng.normal(size=(bsz, length, d)) - 1.0)).data.astype(dtype))
    A = Tensor((-np.exp(rng.normal(size=(d, n)))).astype(dtype))
    B = Tensor(rng.normal(size=(bsz, length, n)).astype(dtype))
    C = Tensor(rng.normal(size=(bsz, length, n)).astype(dtype))
    D = Tensor(rng.normal(size=d).astype(dtype))
    return x, delta, A, B, C, D


def naive(x, delta, A, B, C, D, disc="zoh"):
    """Loop over everything, straight from the equations."""
    bsz, length, d = x.shape
    n = A.shape[1]
    y = np.zeros_like(x)
    for b in range(bsz):
        h = np.zeros((d, n))
        for t in range(length):
            for i in range(d):
                for j in range(n):
                    z = delta[b, t, i] * A[i, j]
                    bbar = (np.exp(z) - 1) / A[i, j] if disc == "zoh" else delta[b, t, i]
                    h[i, j] = np.exp(z) * h[i, j] + bbar * B[b, t, j] * x[b, t, i]
                y[b, t, i] = h[i] @ C[b, t] + D[i] * x[b, t, i]
    return y


@pytest.mark.parametrize("length", [1, 2, 5, 8, 13, 64])
def test_parallel_scan_equals_recurrent(rng, length):
    a = rng.uniform(0, 1, size=(3, length, 4))
    b = rng.normal(size=(3, length, 4))
    h0 = rng.normal(size=(3, 4))
    r = ssm.scan_recurrent(a, b)
    p = ssm.scan_parallel(a, b)
    np.testing.assert_allclose(p, r, atol=1e-12)
    np.testing.assert_allclose(ssm.scan_parallel(a, b, h0), ssm.scan_recurrent(a, b, h0), atol=1e-12)


def test_scan_rejects_unknown_mode(rng):
    with pytest.raises(ValueError):
        ssm.scan(np.ones((1, 2)), np.ones((1, 2)), mode="sideways")
    with pytest.raises(ValueError):
        ssm._discretize(np.ones((1, 2, 3)), -np.ones((3, 2)), "rk4")


@pytest.mark.parametrize("mode", ssm.MODES)
def test_linear_scan_gradcheck(rng, mode):
    a = Tensor(rng.uniform(0.2, 0.95, size=(2, 6, 3)))
    b = Tensor(rng.normal(size=(2, 6, 3)))
    w = rng.normal(size=(2, 6, 3))
    gradcheck(lambda: (ssm.linear_scan(a, b, mode) * w).sum(), [a, b])


@pytest.mark.parametrize("disc", ssm.DISCRETIZATIONS)
def test_selective_scan_matches_naive_loops(rng, disc):
    args = make_inputs(rng)
    ref = naive(*[t.data for t in args], disc=disc)
    for mode in ssm.MODES:
        y = ssm.selective_scan(*args, mode=mode, discretization=disc).data
        np.testing.assert_allclose(y, ref, atol=1e-12)
        y2 = ssm.selective_scan_reference(*args, mode=mode, discretization=disc).data
        np.testing.assert_allclose(y2, ref, atol=1e-12)


def test_recurrent_matches_parallel_to_1e6_on_long_sequences(rng):
    args = make_inputs(rng, bsz=2, length=512, d=16, n=8)
    yp, hp = ssm.selective_scan(*args, mode="parallel", return_state=True)
    yr, hr = ssm.selective_scan(*args, mode="recurrent", return_state=True)
    assert np.abs(yp.data - yr.data).max() < 1e-6
    assert np.abs(hp - hr).max() < 1e-6
    # float32 too: the parallel scan reassociates products, so allow rounding
    args32 = make_inputs(np.random.default_rng(5), bsz=2, length=512, d=16, n=8, dtype=np.float32)
    y32p = ssm.selective_scan(*args32, mode="parallel").data
    y32r = ssm.selective_scan(*args32, mode="recurrent").data
    assert y32p.dtype == np.float32
    assert np.abs(y32p - y32r).max() < 1e-4 * max(1.0, np.abs(y32r).max())


@pytest.mark.parametrize("mode", ssm.MODES)
@pytest.mark.parametrize("disc", ssm.DISCRETIZATIONS)
def test_selective_scan_gradcheck(rng, mode, disc):
    args = make_inputs(rng, bsz=2, length=5, d=3, n=2)
    w = rng.normal(size=(2, 5, 3))
    gradcheck(lambda: (ssm.selective_scan(*args, mode=mode, discretization=disc) * w).sum(), list(args))


def test_fused_backward_matches_composed_autograd(rng):
    args = make_inputs(rng, bsz=2, length=9, d=4, n=3)
    w = rng.normal(size=(2, 9, 4))
    for t in args:
        t.requires_grad = True
    (ssm.selective_scan(*args) * w).sum().backward()
    fused = [t.grad.copy() for t in args]
    for t in args:
        t.grad = None
    (ssm.selective_scan_reference(*args) * w).sum().backward()
    for f, t in zip(fused, args):
        np.testing.assert_allclose(f, t.grad, rtol=1e-10, atol=1e-12)


def test_selective_step_continues_the_scan(rng):
    args = make_inputs(rng, bsz=2, length=10, d=3, n=4)
    x, delta, A, B, C, D = [t.data for t in args]
    full = ssm.selective_scan(*args).data
    h = np.zeros((2, 3, 4))
    outs = []
    for t in range(10):
        y, h = ssm.selective_step(x[:, t], delta[:, t], A, B[:, t], C[:, t], D, h)
        outs.append(y)
    np.testing.assert_allclose(np.stack(outs, 1), full, atol=1e-12)
    _, h_last = ssm.selective_scan(*args, return_state=True)
    np.testing.assert_allclose(h, h_last, atol=1e-12)


def test_scan_is_causal(rng):
    args = list(make_inputs(rng, length=12))
    y1 = ssm.selective_scan(*args).data
    x2 = args[0].data.copy()
    x2[:, 7:] += 3.0
    args[0] = Tensor(x2)
    y2 = ssm.selective_scan(*args).data
    np.testing.assert_array_equal(y1[:, :7], y2[:, :7])


def test_zoh_and_euler_agree_for_small_steps(rng):
    args = list(make_inputs(rng))
    args[1] = Tensor(np.full(args[1].shape, 1e-4))
    yz = ssm.selective_scan(*args, discretization="zoh").data
    ye = ssm.selective_scan(*args, discretization="euler").data
    np.testing.assert_allclose(yz, ye, rtol=1e-3, atol=1e-7)
