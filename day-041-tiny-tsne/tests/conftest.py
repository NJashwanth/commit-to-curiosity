import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def small_X(rng):
    """Three well-separated Gaussian clusters in 10-D, 90 points."""
    c = rng.normal(size=(3, 10)) * 8
    y = np.repeat([0, 1, 2], 30)
    return c[y] + rng.normal(size=(90, 10)), y
