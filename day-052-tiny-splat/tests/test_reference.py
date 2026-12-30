"""Forward render against the independent dense PyTorch reimplementation."""

import numpy as np
import pytest
import torch

from conftest import make_camera, make_scene
from torch_ref import render_ref
from tiny_splat.raster import render


def to_torch(g):
    return {k: torch.tensor(v) for k, v in g.params().items()}


@pytest.mark.parametrize("seed", range(6))
def test_forward_matches_pytorch(seed):
    rng = np.random.default_rng(100 + seed)
    g = make_scene(n=80 + 40 * seed, seed=seed, spread=1.2)
    eye = rng.normal(size=3)
    eye = 3.5 * eye / np.linalg.norm(eye)
    cam = make_camera(eye=eye, w=37 + seed, h=29 + 2 * seed, fx=36.0, fy=34.0)
    degree = seed % 4
    bg = rng.random(3)
    ours = render(g, cam, background=bg, sh_degree=degree).image
    ref = render_ref(to_torch(g), cam, degree, tuple(bg)).numpy()
    assert np.abs(ours - ref).max() < 1e-5


def test_forward_with_gaussians_behind_and_beside_camera():
    cam = make_camera(eye=(1.5, 0.0, 0.3), w=32, h=32, fx=30.0, fy=30.0)
    g = make_scene(n=200, seed=9, spread=2.5)   # some behind the camera, some off screen
    ours = render(g, cam).image
    ref = render_ref(to_torch(g), cam, 3).numpy()
    assert np.abs(ours - ref).max() < 1e-5
