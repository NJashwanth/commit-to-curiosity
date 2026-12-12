import numpy as np
import pytest

from tcfr.games import make
from tcfr.tree import build_tree


@pytest.fixture(scope="session")
def kuhn():
    return build_tree(make("kuhn"))


@pytest.fixture(scope="session")
def leduc():
    return build_tree(make("leduc"))


def random_strategy(tree, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random(tree.n_sa) + 0.05
    sums = np.add.reduceat(x, tree.iset_offset)[tree.sa_iset]
    return x / sums
