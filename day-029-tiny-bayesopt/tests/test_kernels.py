import numpy as np
import pytest

from tbo import kernels as K


def numeric_grad(kernel, X, eps=1e-6):
    theta = kernel.theta.copy()
    G = np.zeros((len(X), len(X), theta.size))
    for i in range(theta.size):
        t = theta.copy()
        t[i] += eps
        kernel.theta = t
        Kp = kernel(X)
        t[i] -= 2 * eps
        kernel.theta = t
        Km = kernel(X)
        G[:, :, i] = (Kp - Km) / (2 * eps)
    kernel.theta = theta
    return G


def all_kernels():
    return {
        "constant": K.Constant(2.0),
        "white": K.White(0.3),
        "rbf": K.RBF(0.7),
        "rbf_ard": K.RBF([0.5, 1.3, 2.0]),
        "matern12": K.Matern(0.8, nu=0.5),
        "matern32": K.Matern([0.6, 1.1, 0.9], nu=1.5),
        "matern52": K.Matern(0.9, nu=2.5),
        "matern52_ard": K.Matern([0.4, 0.9, 1.7], nu=2.5),
        "matern12_ard": K.Matern([0.4, 0.9, 1.7], nu=0.5),
        "rq": K.RationalQuadratic(0.8, alpha=0.6),
        "periodic": K.Periodic(1.2, period=0.7),
        "sum": K.Constant(1.5) * K.RBF(0.5) + K.White(0.1),
        "product": K.RBF(2.0) * K.Periodic(1.0, 0.5),
        "nested": K.Constant(0.5) * (K.RBF(1.0) + K.Matern(0.3, nu=1.5)) * K.RationalQuadratic(1.5, 2.0),
    }


@pytest.mark.parametrize("name", list(all_kernels()))
def test_gradient_matches_finite_differences(name):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(9, 3))
    k = all_kernels()[name]
    Kx, G = k(X, eval_gradient=True)
    assert np.allclose(Kx, k(X))
    assert G.shape == (9, 9, k.n_params)
    assert np.allclose(G, numeric_grad(k, X), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("name", list(all_kernels()))
def test_symmetric_psd_and_diag(name):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(25, 3))
    if name in ("periodic", "product"):
        X = X[:, :1]  # periodic is only PSD in one dimension
    k = all_kernels()[name]
    M = k(X)
    assert np.allclose(M, M.T)
    assert np.linalg.eigvalsh(M).min() > -1e-8
    assert np.allclose(k.diag(X), np.diag(M))


def test_theta_roundtrip_and_bounds():
    k = K.Constant(2.0) * K.RBF([0.5, 3.0]) + K.White(0.01)
    assert np.allclose(k.theta, np.log([2.0, 0.5, 3.0, 0.01]))
    assert k.bounds.shape == (4, 2)
    k.theta = np.log([1.0, 1.0, 2.0, 0.1])
    assert np.allclose(k.k1.k2.values["lengthscale"], [1.0, 2.0])
    with pytest.raises(ValueError):
        k.theta = np.zeros(3)
    names = k.named_theta()
    assert list(names) == ["Constant.value", "RBF.lengthscale", "White.noise"]


def test_fixed_parameters_are_skipped():
    k = K.Constant(2.0, fixed=True) * K.RBF(0.5) + K.White(0.1, fixed=True)
    assert k.n_params == 1
    X = np.linspace(0, 1, 5)[:, None]
    _, G = k(X, eval_gradient=True)
    assert G.shape == (5, 5, 1)
    assert K.Periodic(1.0, 2.0, fixed=("period",)).n_params == 1
    assert K.RBF(1.0, fixed=True).n_params == 0


def test_cross_covariance_and_white():
    X = np.array([[0.0], [1.0]])
    Y = np.array([[0.0], [2.0], [3.0]])
    k = K.RBF(1.0) + K.White(0.5)
    C = k(X, Y)
    assert C.shape == (2, 3)
    assert C[0, 0] == pytest.approx(1.0)  # white noise does not leak into cross terms
    assert C[1, 1] == pytest.approx(np.exp(-0.5))
    with pytest.raises(ValueError):
        k(X, Y, eval_gradient=True)


def test_known_values():
    x, y = np.array([[0.0]]), np.array([[1.0]])
    assert K.Matern(1.0, nu=0.5)(x, y)[0, 0] == pytest.approx(np.exp(-1))
    assert K.Matern(1.0, nu=1.5)(x, y)[0, 0] == pytest.approx((1 + np.sqrt(3)) * np.exp(-np.sqrt(3)))
    assert K.Matern(1.0, nu=2.5)(x, y)[0, 0] == pytest.approx((1 + np.sqrt(5) + 5 / 3) * np.exp(-np.sqrt(5)))
    assert K.RationalQuadratic(1.0, 1.0)(x, y)[0, 0] == pytest.approx(1 / 1.5)
    p = K.Periodic(1.0, period=0.25)
    assert p(x, np.array([[2.0]]))[0, 0] == pytest.approx(1.0)  # exactly periodic


def test_rq_approaches_rbf_for_large_alpha():
    X = np.linspace(-2, 2, 7)[:, None]
    assert np.allclose(K.RationalQuadratic(0.7, alpha=1e6)(X), K.RBF(0.7)(X), atol=1e-5)


def test_composition_with_scalars_and_repr():
    k = 2.0 * K.RBF(1.0) + 0.5
    assert isinstance(k, K.Sum)
    X = np.zeros((1, 1))
    assert k(X)[0, 0] == pytest.approx(2.5)
    k2 = K.RBF(1.0) * 3 + K.White(0.1)
    assert k2(X)[0, 0] == pytest.approx(3.1)
    k3 = 1.0 + K.RBF(1.0)
    assert k3(X)[0, 0] == pytest.approx(2.0)
    r = repr(K.Constant(1.0) * (K.RBF([1.0, 2.0]) + K.Matern(0.5, nu=1.5)))
    assert "RBF(lengthscale=[1, 2])" in r and "nu=1.5" in r and "(" in r
    with pytest.raises(TypeError):
        K.RBF(1.0) + "x"


def test_validation():
    with pytest.raises(ValueError):
        K.RBF(-1.0)
    with pytest.raises(ValueError):
        K.Matern(1.0, nu=3.5)
    with pytest.raises(ValueError):
        K.RationalQuadratic([1.0, 2.0])
    with pytest.raises(ValueError):
        K.RBF([1.0, 2.0])(np.zeros((2, 3)))


def test_clone_is_independent():
    k = K.RBF(1.0)
    c = k.clone()
    c.theta = np.log([5.0])
    assert float(k.values["lengthscale"]) == 1.0
