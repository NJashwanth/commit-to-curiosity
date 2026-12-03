import numpy as np
import pytest

from w2v.model import (
    cbow_loss_grad,
    dense,
    gradient_check,
    neg_log_sigmoid,
    numerical_gradient,
    relative_error,
    sgns_loss_grad,
    sigmoid,
)


def test_sigmoid_is_stable_and_correct():
    x = np.array([-1000.0, -2.0, 0.0, 3.0, 1000.0])
    s = sigmoid(x)
    assert np.all(np.isfinite(s))
    np.testing.assert_allclose(s[1:4], 1 / (1 + np.exp(-x[1:4])))
    assert s[0] == 0.0 and s[-1] == 1.0
    np.testing.assert_allclose(neg_log_sigmoid(np.array([0.0])), [np.log(2)])
    assert np.isfinite(neg_log_sigmoid(np.array([-1000.0]))).all()


@pytest.mark.parametrize("model", ["sgns", "cbow"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gradient_check_matches_to_1e6(model, seed):
    err = gradient_check(model, seed=seed)
    assert err["W_in"] < 1e-6, err
    assert err["W_out"] < 1e-6, err


def test_gradient_check_unknown_model():
    with pytest.raises(ValueError):
        gradient_check("glove")


def test_sgns_loss_at_zero_vectors_is_known():
    W_in = np.zeros((4, 3))
    W_out = np.zeros((4, 3))
    loss, g = sgns_loss_grad(W_in, W_out, np.array([0, 1]), np.array([2, 3]), np.array([[1, 2], [0, 3]]))
    # every dot product is 0, so each of the 2 * (1 + 2) terms is log 2
    assert loss == pytest.approx(6 * np.log(2))
    assert g.out_rows.tolist() == [2, 3, 1, 2, 0, 3]


def test_sgns_gradient_step_lowers_loss():
    rng = np.random.default_rng(3)
    W_in = rng.normal(0, 0.1, (10, 4))
    W_out = rng.normal(0, 0.1, (10, 4))
    c, o, n = np.array([1, 2, 3]), np.array([4, 5, 6]), rng.integers(0, 10, (3, 5))
    before, g = sgns_loss_grad(W_in, W_out, c, o, n)
    G_in, G_out = dense(g, W_in.shape, W_out.shape)
    after, _ = sgns_loss_grad(W_in - 0.1 * G_in, W_out - 0.1 * G_out, c, o, n)
    assert after < before


def test_cbow_ignores_masked_slots_and_averages():
    rng = np.random.default_rng(0)
    W_in = rng.normal(size=(6, 3))
    W_out = rng.normal(size=(6, 3))
    t = np.array([0])
    negs = np.array([[1]])
    ctx_a = np.array([[2, 3, 5, 5]])
    ctx_b = np.array([[2, 3, 4, 1]])
    mask = np.array([[True, True, False, False]])
    la, ga = cbow_loss_grad(W_in, W_out, t, ctx_a, mask, negs)
    lb, gb = cbow_loss_grad(W_in, W_out, t, ctx_b, mask, negs)
    assert la == pytest.approx(lb)
    assert ga.in_rows.tolist() == [2, 3]
    np.testing.assert_allclose(ga.d_in[0], ga.d_in[1])  # each gets half of dL/dh


def test_cbow_requires_a_context_word():
    W = np.zeros((3, 2))
    with pytest.raises(ValueError):
        cbow_loss_grad(W, W, np.array([0]), np.array([[1, 2]]), np.array([[False, False]]), np.array([[1]]))


def test_numerical_gradient_on_quadratic():
    M = np.array([[1.0, -2.0], [0.5, 3.0]])
    G = numerical_gradient(lambda: float((M**2).sum()), M)
    np.testing.assert_allclose(G, 2 * M, atol=1e-8)
    assert relative_error(G, 2 * M) < 1e-8
    assert relative_error(np.zeros(2), np.zeros(2)) == 0.0


def test_cbow_full_update_is_n_times_the_true_gradient():
    rng = np.random.default_rng(4)
    W_in = rng.normal(size=(9, 4))
    W_out = rng.normal(size=(9, 4))
    t = np.array([0, 1])
    ctx = np.array([[2, 3, 4, 5], [6, 7, 8, 2]])
    mask = np.array([[True, True, True, False], [True, True, False, False]])
    negs = np.array([[1, 3], [0, 4]])
    le, ge = cbow_loss_grad(W_in, W_out, t, ctx, mask, negs, "exact")
    lf, gf = cbow_loss_grad(W_in, W_out, t, ctx, mask, negs, "full")
    assert le == lf
    n = np.repeat(mask.sum(axis=1), mask.sum(axis=1))[:, None]
    np.testing.assert_allclose(gf.d_in, ge.d_in * n)
    np.testing.assert_allclose(gf.d_out, ge.d_out)
    with pytest.raises(ValueError):
        cbow_loss_grad(W_in, W_out, t, ctx, mask, negs, "half")
