import json
import zipfile

import numpy as np
import pytest

from tiny_splat import scene as procedural
from tiny_splat.data import (area_downsample, composite_white, load_split, prepare_scene,
                             save_png)


@pytest.fixture(scope="module")
def tiny_scene(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy")
    procedural.generate(out, res=32, counts=(4, 2, 3), seed=1, ss=2)
    return out


def test_generated_layout(tiny_scene):
    meta = json.loads((tiny_scene / "transforms_train.json").read_text())
    assert len(meta["frames"]) == 4 and np.isclose(meta["camera_angle_x"], 0.6911112070083618)
    assert (tiny_scene / "test" / "r_2.png").exists()


def test_load_split_white_background(tiny_scene):
    views = load_split(tiny_scene, "train")
    assert len(views) == 4
    v = views[0]
    assert v.image.shape == (32, 32, 3) and v.image.min() >= 0 and v.image.max() <= 1
    assert np.allclose(v.image[0, 0], 1.0)          # corners are background
    assert v.image[16, 16].mean() < 0.99           # the object is in the middle
    uv, z = v.camera.project(np.zeros((1, 3)))
    assert np.allclose(uv, [[16, 16]], atol=1e-6) and np.isclose(z[0], procedural.RADIUS)


def test_test_split_is_a_circle(tiny_scene):
    views = load_split(tiny_scene, "test")
    heights = [v.camera.center[2] for v in views]
    assert np.allclose(heights, procedural.RADIUS * np.sin(np.radians(30)))


def test_composite_white():
    rgba = np.array([[[1.0, 0.0, 0.0, 0.25]]])
    assert np.allclose(composite_white(rgba), [[[1.0, 0.75, 0.75]]])


def test_area_downsample_premultiplied():
    rgba = np.zeros((4, 4, 4))
    rgba[:2, :2] = [1.0, 0.0, 0.0, 1.0]   # one opaque red quadrant, rest transparent black
    small = area_downsample(rgba, 2)
    assert np.allclose(small[0, 0], [1, 0, 0, 1]) and np.allclose(small[1, 1], [0, 0, 0, 0])
    half = area_downsample(np.concatenate([rgba[:2, :2], rgba[:2, 2:]], 1), 1)
    assert np.allclose(half[0, 0], [1, 0, 0, 0.5])   # color is not darkened by transparency
    assert area_downsample(rgba, 4) is rgba
    odd = area_downsample(np.ones((5, 5, 4)), 2)
    assert odd.shape == (2, 2, 4) and np.allclose(odd, 1.0)


def test_prepare_scene_from_folder_and_zip(tiny_scene, tmp_path):
    out = prepare_scene(tiny_scene, tmp_path / "small", 16)
    views = load_split(out, "val")
    assert len(views) == 2 and views[0].image.shape == (16, 16, 3)
    assert np.isclose(views[0].camera.fx, load_split(tiny_scene, "val")[0].camera.fx / 2)
    z = tmp_path / "scene.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in tiny_scene.rglob("*"):
            f.write(p, "nerf_synthetic/lego/" + str(p.relative_to(tiny_scene)))
    out2 = prepare_scene(z, tmp_path / "fromzip", 8)
    assert load_split(out2, "test")[0].image.shape == (8, 8, 3)
    assert not (tmp_path / "fromzip_unzip").exists()


def test_prepare_scene_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_scene(tmp_path, tmp_path / "o", 8)
    z = tmp_path / "empty.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("readme.txt", "nothing")
    with pytest.raises(FileNotFoundError):
        prepare_scene(z, tmp_path / "o2", 8)


def test_save_png_rgb(tmp_path):
    save_png(tmp_path / "a.png", np.full((2, 3, 3), 0.5))
    from PIL import Image
    with Image.open(tmp_path / "a.png") as im:
        assert im.size == (3, 2) and im.mode == "RGB"


def test_tracer_misses_and_hits():
    o = np.array([[0, 0, 5.0], [0, 0, 5.0], [5.0, 5.0, 5.0]])
    d = np.array([[0, 0, -1.0], [1.0, 0, 0], [0, 0, 1.0]])
    rgb, hit = procedural.trace(o, d)
    assert hit.tolist() == [True, False, False]
    assert np.all(rgb[1] == 0)
    rgb, hit = procedural.trace(o[1:], d[1:])
    assert not hit.any()
