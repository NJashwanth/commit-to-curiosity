import math

import numpy as np
import pytest

from tbo import acquisition as acq


def test_norm_cdf_pdf():
    assert acq.norm_cdf(0.0) == pytest.approx(0.5)
    assert acq.norm_cdf(1.96) == pytest.approx(0.9750021048517795, abs=1e-12)
    assert acq.norm_cdf(-40) == 0.0 and acq.norm_cdf(-30) > 0  # erfc keeps the far tail
    assert acq.norm_pdf(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi))


def test_expected_improvement_matches_monte_carlo():
    rng = np.random.default_rng(0)
    mu, sd, best = 0.3, 0.7, 0.5
    samples = rng.normal(mu, sd, size=2_000_000)
    mc = np.maximum(best - samples, 0).mean()
    assert acq.expected_improvement(mu, sd, best)[()] == pytest.approx(mc, rel=3e-3)
    # with xi the target moves down
    assert acq.expected_improvement(mu, sd, best, xi=0.2) < acq.expected_improvement(mu, sd, best)


def test_expected_improvement_zero_sigma_and_monotone():
    ei = acq.expected_improvement(np.array([0.0, 2.0]), np.array([0.0, 0.0]), 1.0)
    assert np.allclose(ei, [1.0, 0.0])
    # more uncertainty at the same mean is never worth less
    s = np.linspace(0.01, 3, 50)
    assert np.all(np.diff(acq.expected_improvement(np.ones(50), s, 0.0)) > 0)


def test_probability_of_improvement():
    assert acq.probability_of_improvement(0.0, 1.0, 0.0, xi=0.0) == pytest.approx(0.5)
    p = acq.probability_of_improvement(np.array([-1.0, 1.0]), np.array([0.0, 0.0]), 0.0, xi=0.0)
    assert np.allclose(p, [1.0, 0.0])


def test_lower_confidence_bound():
    v = acq.lower_confidence_bound(np.array([1.0, 1.0]), np.array([0.1, 1.0]), kappa=2.0)
    assert np.allclose(v, [-0.8, 1.0])


def test_maximize_finds_interior_and_corner_maxima():
    rng = np.random.default_rng(0)
    b = np.array([[-1.0, 1.0], [0.0, 2.0]])
    x, v = acq.maximize(lambda X: -((X - [0.3123, 1.777]) ** 2).sum(axis=1), b, rng, n_random=200)
    assert np.allclose(x, [0.3123, 1.777], atol=1e-4) and v == pytest.approx(0, abs=1e-8)
    x, _ = acq.maximize(lambda X: X.sum(axis=1), b, rng, n_random=200,
                        incumbents=np.array([[0.0, 1.0]]))
    assert np.allclose(x, [1.0, 2.0], atol=1e-4)
