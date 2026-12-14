import numpy as np

from tqr import qr, render


def test_png_geometry():
    q = qr.make("render me")
    img = render.to_image(q.modules, scale=3, border=2)
    assert img.size == ((q.size + 4) * 3,) * 2
    px = np.asarray(img)
    assert px[0, 0] == 255 and px[6, 6] == 0  # quiet zone, then the finder corner
    back = px[6::3, 6::3][: q.size, : q.size] == 0
    assert np.array_equal(back, q.modules.astype(bool))


def test_svg_has_one_run_per_dark_stretch():
    m = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 1, 1], [0, 0, 0, 1]], np.uint8)
    svg = render.to_svg(m, border=1)
    assert svg.startswith("<svg") and svg.count("z") == 5
    assert 'viewBox="0 0 6 6"' in svg and "M1 1h2" in svg


def test_text_half_blocks():
    m = np.array([[1, 0], [1, 1]], np.uint8)
    assert render.to_text(m, border=0) == "█▄"
    assert render.to_text(m, border=0, invert=True) == " ▀"
    odd = render.to_text(np.ones((3, 3), np.uint8), border=0)
    assert odd.split("\n") == ["█" * 3, "▀" * 3]
    q = qr.make("x")
    assert len(str(q).split("\n")) == (q.size + 4 + 1) // 2
