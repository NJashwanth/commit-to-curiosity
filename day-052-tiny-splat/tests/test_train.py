import json

import numpy as np
import pytest

from tiny_splat import scene as procedural
from tiny_splat.data import load_split
from tiny_splat.train import TrainConfig, evaluate, load_run, scene_extent, train


@pytest.fixture(scope="module")
def small_scene(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    procedural.generate(out, res=24, counts=(6, 1, 2), seed=2, ss=1)
    return out


def test_scene_extent(small_scene):
    views = load_split(small_scene, "train")
    centers = np.stack([v.camera.center for v in views])
    assert np.isclose(scene_extent(views),
                      1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())


def test_training_reduces_loss_and_densifies(small_scene, tmp_path):
    cfg = TrainConfig(iters=80, n_init=300, sh_every=30, densify_from=10, densify_until=60,
                      densify_every=10, opacity_reset_every=40, log_every=10,
                      grad_threshold=0.00005, max_gaussians=2000)
    logs = []
    g, hist = train(small_scene, tmp_path / "run", cfg, log=logs.append)
    assert hist[-1]["loss"] < 0.6 * hist[0]["loss"]
    assert any("densify" in line for line in logs)
    assert hist[-1]["sh_degree"] == 2
    h, info = load_run(tmp_path / "run")
    assert len(h) == len(g) and info["sh_degree"] == 2
    assert json.loads((tmp_path / "run" / "history.json").read_text())[-1]["iter"] == 80
    res = evaluate(h, load_split(small_scene, "test"), info["sh_degree"])
    assert res["views"] == 2 and 5 < res["psnr"] < 60 and 0 < res["ssim"] <= 1
