import io

import numpy as np
import pytest
from PIL import Image, ImageOps

from tqr import photo, qr, render, scan

URL = "https://github.com/NJashwanth/commit-to-curiosity"


@pytest.fixture(scope="module")
def code():
    return qr.make(URL, "M")


def test_otsu_and_box_mean():
    a = np.r_[np.full(500, 40.0), np.full(500, 210.0)].reshape(20, 50)
    t = scan.otsu_threshold(a)
    assert 40 < t < 210
    rng = np.random.default_rng(0)
    g = rng.random((9, 11)) * 255
    fast = scan.box_mean(g, 2)
    assert fast[4, 5] == pytest.approx(g[2:7, 3:8].mean())
    assert fast[0, 0] == pytest.approx(g[:3, :3].mean())
    with pytest.raises(ValueError):
        scan.threshold_map(g, "magic")


def test_homography_maps_its_points():
    src = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], float)
    dst = np.array([(5, 3), (40, 8), (38, 50), (2, 41)], float)
    H = scan.homography(src, dst)
    assert np.allclose(scan.apply_h(H, src), dst)


def test_clean_render(code):
    r = scan.scan(render.to_image(code.modules, scale=5))
    assert r.text == URL and r.method == "otsu" and r.decoded.errors == 0
    assert r.alignment is not None
    tl = r.corners[0]
    assert np.allclose(tl, (20, 20), atol=1.5)  # 4-module quiet zone at 5 px


@pytest.mark.parametrize("angle", [0, 33, 90, 135, 180, 270, 311])
def test_rotations(code, angle):
    assert scan.scan(photo.photograph(code.modules, angle=angle, seed=angle)).text == URL


@pytest.mark.parametrize("kw", [
    dict(tilt=0.3, angle=12), dict(blur=1.2), dict(noise=35), dict(contrast=0.25, noise=4),
    dict(gradient=0.8), dict(angle=-20, tilt=0.2, blur=0.8, noise=10, gradient=0.4, contrast=0.6),
])
def test_camera_effects(code, kw):
    assert scan.scan(photo.photograph(code.modules, seed=3, **kw)).text == URL


def test_uneven_light_needs_the_local_threshold(code):
    img = photo.photograph(code.modules, gradient=0.8, seed=2)
    with pytest.raises(scan.dec.DecodeError):
        scan.scan(img, methods=("otsu",), try_inverted=False)
    assert scan.scan(img, methods=("adaptive",)).method == "adaptive"


def test_mirror_and_inverted(code):
    img = photo.photograph(code.modules, angle=10, seed=1)
    r = scan.scan(ImageOps.mirror(img))
    assert r.text == URL and r.decoded.mirrored
    r = scan.scan(ImageOps.invert(img))
    assert r.text == URL and "inverted" in r.method


def test_small_and_large_versions():
    small = qr.make("1", "L")
    assert scan.scan(photo.photograph(small.modules, angle=25, seed=2)).text == "1"
    big = qr.make("y" * 700, "M")
    assert big.version >= 20
    r = scan.scan(photo.photograph(big.modules, scale=4, angle=7, seed=2))
    assert r.text == "y" * 700 and r.decoded.version == big.version


def test_wrong_size_guess_is_fixed_by_version_blocks(monkeypatch):
    big = qr.make("v" * 300, "Q")
    assert big.version >= 7
    real = scan.estimate_dimension
    monkeypatch.setattr(scan, "estimate_dimension", lambda *a: real(*a) + 8)
    r = scan.scan(render.to_image(big.modules, scale=4))
    assert r.text == "v" * 300


def test_stained_symbol_reads_at_level_h():
    q = qr.make("stains happen", "H", version=5, boost=False)
    dirty = photo.stain(q.modules, 0.12, seed=4, colour=0)
    assert (dirty != q.modules).sum() > 0
    r = scan.scan(photo.photograph(dirty, seed=4, angle=15))
    assert r.text == "stains happen" and (r.decoded.errors + r.decoded.erasures) > 0


def test_not_found():
    with pytest.raises(scan.NotFound):
        scan.scan(Image.new("L", (200, 200), 255))
    q = qr.make("half")
    img = render.to_image(q.modules, scale=6)
    with pytest.raises(scan.dec.DecodeError):
        scan.scan(img.crop((0, 0, img.size[0], img.size[1] // 2)))


def test_rgb_arrays_and_overlay(code):
    img = photo.photograph(code.modules, angle=20, seed=5).convert("RGB")
    r = scan.scan(np.asarray(img))
    assert r.text == URL
    over = scan.debug_overlay(img, r)
    assert over.size == img.size and over.mode == "RGB"
    assert scan.debug_overlay(np.asarray(img.convert("L")), r).size == img.size


def test_photograph_is_seeded(code):
    a = photo.photograph(code.modules, noise=10, tilt=0.2, gradient=0.3, seed=9)
    b = photo.photograph(code.modules, noise=10, tilt=0.2, gradient=0.3, seed=9)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert photo.photograph(code.modules, canvas=400).size == (400, 400)


def test_reads_segno_png():
    segno = pytest.importorskip("segno")
    buf = io.BytesIO()
    segno.make("segno made this", error="H", micro=False).save(buf, kind="png", scale=6)
    assert scan.scan(Image.open(buf)).text == "segno made this"


def test_zxing_reads_our_photos(code):
    zxingcpp = pytest.importorskip("zxingcpp")
    img = photo.photograph(code.modules, angle=30, tilt=0.15, seed=6)
    assert [r.text for r in zxingcpp.read_barcodes(img)] == [URL]
