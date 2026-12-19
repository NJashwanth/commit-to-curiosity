import numpy as np
import pytest

from ttsne.fft import fast_len, lagrange_derivatives, lagrange_weights, n_boxes_for, repulsive_fft
from ttsne.gradient import repulsive_exact


def test_fast_len():
    assert [fast_len(n) for n in (1, 7, 99, 299, 601, 1000, 1025)] == [1, 8, 100, 300, 625, 1000, 1080]


@pytest.mark.parametrize("p", [2, 3, 5])
def test_lagrange_reproduces_polynomials(p):
    x = np.linspace(0, 0.999, 41)
    W = lagrange_weights(x, p)
    t = (np.arange(p) + 0.5) / p
    assert np.allclose(W.sum(1), 1.0)
    for deg in range(p):
        assert np.allclose(W @ t**deg, x**deg)
        D = lagrange_derivatives(x, p)
        assert np.allclose(D @ t**deg, deg * x ** max(deg - 1, 0) if deg else 0.0)


def test_boxes():
    assert n_boxes_for(3.0) == 50
    assert n_boxes_for(120.2) == 121


@pytest.mark.parametrize("scale", [0.5, 5.0, 20.0])
def test_direct_mode_close_to_exact(rng, scale):
    Y = rng.normal(size=(1500, 2)) * scale
    F0, Z0 = repulsive_exact(Y)
    F, Z, info = repulsive_fft(Y)
    assert abs(Z - Z0) / Z0 < 1e-2
    assert np.linalg.norm(F - F0) / np.linalg.norm(F0) < 6e-2
    assert info["grid"] == info["boxes"] * 3 and info["fft_size"] >= 2 * info["grid"] - 1


def test_accuracy_improves_with_interpolation_points(rng):
    Y = rng.normal(size=(1000, 2)) * 8
    F0, _ = repulsive_exact(Y)
    err = lambda F: np.linalg.norm(F - F0) / np.linalg.norm(F0)  # noqa: E731
    d = [err(repulsive_fft(Y, n_interp=p)[0]) for p in (2, 3, 5)]
    g = [err(repulsive_fft(Y, n_interp=p, mode="gradient")[0]) for p in (3, 5)]
    assert d[0] > d[1] > d[2]
    assert g[0] > g[1]
    assert g[0] > d[1]  # differentiating the interpolant costs an order of accuracy
    small = rng.normal(size=(300, 2)) * 0.3
    F0s, _ = repulsive_exact(small)
    assert np.linalg.norm(repulsive_fft(small, n_interp=5)[0] - F0s) / np.linalg.norm(F0s) < 1e-6


def test_errors_and_degenerate_input(rng):
    with pytest.raises(ValueError):
        repulsive_fft(rng.normal(size=(10, 3)))
    with pytest.raises(ValueError):
        repulsive_fft(rng.normal(size=(10, 2)), mode="nope")
    F, Z, _ = repulsive_fft(np.zeros((4, 2)))
    assert np.allclose(F, 0) and Z == pytest.approx(12.0, rel=1e-6)
    F, Z, info = repulsive_fft(rng.normal(size=(50, 2)), n_boxes=7)
    assert info["boxes"] == 7
