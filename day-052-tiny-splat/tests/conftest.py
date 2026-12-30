import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tiny_splat.camera import Camera, look_at  # noqa: E402
from tiny_splat.gaussians import random_init  # noqa: E402


def make_camera(eye=(3.0, 0.5, 1.0), w=40, h=36, fx=40.0, fy=42.0):
    R, t = look_at(eye, (0.0, 0.0, 0.0))
    return Camera(w, h, fx, fy, w / 2.0, h / 2.0, R, t)


def make_scene(n=120, seed=0, opacity=0.6, spread=1.0):
    rng = np.random.default_rng(seed)
    g = random_init(n, [-spread] * 3, [spread] * 3, rng, opacity=opacity)
    g.sh = g.sh + rng.normal(0, 0.3, g.sh.shape)
    g.quats = rng.normal(size=(n, 4))
    g.log_scales = g.log_scales + rng.normal(0, 0.3, (n, 3))
    g.opacity_logits = g.opacity_logits + rng.normal(0, 1.0, n)
    return g


@pytest.fixture
def camera():
    return make_camera()


@pytest.fixture
def scene():
    return make_scene()
