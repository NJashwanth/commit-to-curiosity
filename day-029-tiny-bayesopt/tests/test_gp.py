import numpy as np
import pytest

from tbo import kernels as K
from tbo.gp import GaussianProcess, NotFittedError, _cholesky


def data(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 1))
    y = np.sin(6 * X[:, 0]) + 0.1 * rng.normal(size=n)
    return X, y


def test_interpolates_noise_free_data():
    X = np.linspace(0, 1, 6)[:, None]
    y = np.sin(5 * X[:, 0])
    gp = GaussianProcess(K.RBF(0.3), optimize=False).fit(X, y)
    m, s = gp.predict(X, return_std=True)
    assert np.allclose(m, y, atol=1e-6)
    assert np.all(s < 1e-3)
    _, s_far = gp.predict([[5.0]], return_std=True)
    assert s_far[0] == pytest.approx(y.std(), rel=1e-6)  # back to the prior far away


def test_lml_matches_multivariate_normal_density():
    X, y = data()
    k = K.Constant(0.8) * K.Matern(0.4, nu=1.5) + K.White(0.05)
    gp = GaussianProcess(k, optimize=False, normalize_y=False, jitter=0.0).fit(X, y)
    C = k(X)
    sign, logdet = np.linalg.slogdet(C)
    direct = -0.5 * y @ np.linalg.solve(C, y) - 0.5 * logdet - 0.5 * len(y) * np.log(2 * np.pi)
    assert gp.log_marginal_likelihood() == pytest.approx(direct, rel=1e-10)


def test_lml_gradient_matches_finite_differences():
    X, y = data(15)
    k = K.Constant(1.2) * K.RBF(0.3) + K.Constant(0.3) * K.Periodic(0.8, 0.5) + K.White(0.02)
    gp = GaussianProcess(k, optimize=False).fit(X, y)
    theta = gp.kernel.theta
    _, g = gp.log_marginal_likelihood(theta, eval_gradient=True)
    eps = 1e-6
    num = []
    for i in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        num.append((gp.log_marginal_likelihood(tp) - gp.log_marginal_likelihood(tm)) / (2 * eps))
    assert np.allclose(g, num, rtol=1e-5, atol=1e-6)


def test_fit_increases_lml_and_recovers_lengthscale():
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 10, size=(150, 1))
    true = K.Constant(2.0) * K.RBF(0.8) + K.White(0.01)
    prior = GaussianProcess(true, optimize=False)
    f = prior.sample_y(X, 1, rng=rng)[:, 0]
    start = K.Constant(1.0) * K.RBF(3.0) + K.White(0.5)
    gp0 = GaussianProcess(start, optimize=False, normalize_y=False).fit(X, f)
    gp = GaussianProcess(start, normalize_y=False, n_restarts=2, seed=1).fit(X, f)
    assert gp.log_marginal_likelihood() > gp0.log_marginal_likelihood() + 50
    ls = float(gp.kernel.k1.k2.values["lengthscale"])
    noise = float(gp.kernel.k2.values["noise"])
    assert 0.6 < ls < 1.05
    assert 0.004 < noise < 0.02
    assert gp.fit_report["lml"] == pytest.approx(gp.log_marginal_likelihood())
    assert len(gp.fit_report["lml_per_start"]) >= 1


def test_ard_learns_irrelevant_dimension():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(80, 2))
    y = np.sin(3 * X[:, 0])  # second input does nothing
    gp = GaussianProcess(K.Constant(1.0) * K.RBF([1.0, 1.0]) + K.White(1e-4), seed=3).fit(X, y)
    l0, l1 = gp.kernel.k1.k2.values["lengthscale"]
    assert l1 > 10 * l0


def test_predict_cov_consistent_with_std_and_samples():
    X, y = data()
    gp = GaussianProcess(K.RBF(0.2) + K.White(0.01), optimize=False).fit(X, y)
    Xs = np.linspace(0, 1, 30)[:, None]
    m, cov = gp.predict(Xs, return_cov=True)
    _, s = gp.predict(Xs, return_std=True)
    assert np.allclose(np.sqrt(np.diag(cov)), s, atol=1e-8)
    S = gp.sample_y(Xs, 4000, rng=np.random.default_rng(0))
    assert S.shape == (30, 4000)
    assert np.allclose(S.mean(axis=1), m, atol=0.05)
    assert np.allclose(S.std(axis=1), s, rtol=0.1, atol=0.02)
    assert gp.predict(Xs).shape == (30,)


def test_prior_before_fit():
    gp = GaussianProcess(K.Constant(4.0) * K.RBF(1.0))
    Xs = np.linspace(0, 1, 5)[:, None]
    m, s = gp.predict(Xs, return_std=True)
    assert np.allclose(m, 0) and np.allclose(s, 2.0)
    m, cov = gp.predict(Xs, return_cov=True)
    assert cov.shape == (5, 5)
    assert np.allclose(gp.predict(Xs), 0)
    assert gp.sample_y(Xs, 3).shape == (5, 3)
    with pytest.raises(NotFittedError):
        gp.log_marginal_likelihood()


def test_input_validation_and_constant_targets():
    gp = GaussianProcess(K.RBF(1.0), optimize=False)
    with pytest.raises(ValueError):
        gp.fit(np.zeros((3, 1)), np.zeros(2))
    with pytest.raises(ValueError):
        gp.fit(np.zeros((0, 1)), np.zeros(0))
    gp.fit(np.array([[0.0], [1.0]]), np.array([3.0, 3.0]))  # zero std must not divide by zero
    assert np.allclose(gp.predict([[0.5]]), 3.0)


def test_duplicate_points_need_jitter():
    X = np.array([[0.0], [0.0], [1.0]])
    gp = GaussianProcess(K.RBF(1.0), optimize=False, jitter=0.0).fit(X, [1.0, 1.0, 0.0])
    assert np.isfinite(gp.predict([[0.5]])).all()
    with pytest.raises(np.linalg.LinAlgError):
        _cholesky(-np.eye(2), 0.0)


def test_lml_is_minus_inf_when_not_psd():
    # a periodic kernel on a 3-D Euclidean distance is indefinite, and jitter
    # escalation cannot rescue an eigenvalue near -2
    X = np.random.default_rng(4).normal(size=(25, 3))
    gp = GaussianProcess(K.Periodic(1.2, 0.7) + K.White(1e-6), optimize=False)
    gp.X, gp.y = X, np.zeros(25)
    v, g = gp.log_marginal_likelihood(eval_gradient=True)
    assert v == -np.inf and g.shape == (3,)
    assert gp.log_marginal_likelihood() == -np.inf


def test_matches_sklearn():
    sk = pytest.importorskip("sklearn.gaussian_process")
    from sklearn.gaussian_process import kernels as S

    X, y = data(20, seed=5)
    ours = K.Constant(1.3) * K.Matern(0.4, nu=2.5) + K.White(0.02)
    theirs = S.ConstantKernel(1.3) * S.Matern(0.4, nu=2.5) + S.WhiteKernel(0.02)
    gp = GaussianProcess(ours, optimize=False).fit(X, y)
    ref = sk.GaussianProcessRegressor(theirs, optimizer=None, normalize_y=True).fit(X, y)
    Xs = np.linspace(-0.2, 1.2, 50)[:, None]
    m, s = gp.predict(Xs, return_std=True)
    rm, rs = ref.predict(Xs, return_std=True)
    assert np.allclose(m, rm, atol=1e-9) and np.allclose(s, rs, atol=1e-9)
    assert gp.log_marginal_likelihood() == pytest.approx(ref.log_marginal_likelihood_value_, abs=1e-9)
