import io
import itertools

import numpy as np
import pytest
from PIL import Image

from conftest import pillow_decode, pillow_encode, textured
from tjpeg import decoder, encoder
from tjpeg.images import scene
from tjpeg.metrics import psnr

SIZES = [(1, 1), (2, 2), (3, 5), (17, 33), (45, 61), (100, 3)]
MODES = [{}, {"optimize": True}, {"progressive": True}, {"restart_marker_blocks": 2},
         {"progressive": True, "restart_marker_blocks": 3}]


@pytest.mark.parametrize("h,w", SIZES)
def test_pillow_files_decode_to_identical_pixels(h, w):
    a = textured(h, w, seed=h + w)
    for sub, kw, q in itertools.product((0, 1, 2), MODES, (5, 75, 100)):
        data = pillow_encode(a, quality=q, subsampling=sub, **kw)
        assert np.array_equal(decoder.decode(data), pillow_decode(data)), (sub, kw, q)


@pytest.mark.parametrize("sub", ["440", "411", "420"])
def test_other_sampling_factors_decode_like_libjpeg(sub):
    a = textured(37, 53, seed=3)
    for kw in ({}, {"progressive": True}, {"restart_interval": 1}):
        data = encoder.encode(a, 70, sub, **kw)
        assert np.array_equal(decoder.decode(data), pillow_decode(data))


def test_grayscale_and_round_trip():
    g = scene(50, 70)[:, :, 0]
    for kw in ({}, {"progressive": True}):
        data = pillow_encode(g, quality=60, **kw)
        out = decoder.decode(data)
        assert out.shape == g.shape and np.array_equal(out, pillow_decode(data))
    a = scene(64, 64)
    assert psnr(a, decoder.decode(encoder.encode(a, 95, "444"))) > 38


def test_box_upsampling_option_differs_from_fancy():
    a = scene(48, 48)
    data = encoder.encode(a, 90)
    fancy, box = decoder.decode(data), decoder.decode(data, fancy=False)
    assert not np.array_equal(fancy, box)
    assert psnr(a, fancy) > psnr(a, box)


def test_partial_progressive_decode_improves_with_each_scan():
    a = scene(96, 96)
    data = encoder.encode(a, 85, progressive=True)
    scores = [psnr(a, decoder.decode(data, max_scans=n)) for n in range(1, 11)]
    assert scores[-1] == psnr(a, decoder.decode(data))
    assert scores[0] < 25 < scores[-1]
    assert scores == sorted(scores) or max(scores) == scores[-1]


def test_parse_reports_structure():
    data = pillow_encode(textured(20, 30), quality=80, progressive=True, comment="hello")
    jf = decoder.parse(data, decode_scans=False)
    assert jf.sof == 0xC2 and jf.frame.progressive
    assert jf.jfif == {"version": "1.01", "units": 0, "density": (1, 1)}
    assert jf.comments == [b"hello"]
    assert len(jf.scans) == 10 and jf.scans[0].comps == [1, 2, 3]
    assert [m for _, m, _ in jf.markers][:2] == [0xD8, 0xE0]
    assert np.all(jf.frame.components[0].coefs == 0)


def test_adobe_rgb_files():
    a = textured(24, 24)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=90, keep_rgb=True)
    data = buf.getvalue()
    jf = decoder.parse(data)
    assert jf.adobe_transform == 0
    assert np.array_equal(decoder.to_pixels(jf), pillow_decode(data))


def test_sixteen_bit_quantization_tables():
    a = textured(16, 16)
    table = [300] * 64
    data = pillow_encode(a, qtables=[table, table], subsampling=0)
    jf = decoder.parse(data)
    assert jf.sof == 0xC1 and jf.qprecision[0] == 16
    assert np.array_equal(decoder.to_pixels(jf), pillow_decode(data))


def test_cmyk_is_rejected():
    buf = io.BytesIO()
    Image.new("CMYK", (8, 8)).save(buf, "JPEG")
    with pytest.raises(decoder.JPEGError, match="4-component"):
        decoder.decode(buf.getvalue())


def _good():
    return encoder.encode(textured(16, 16), 75, "444")


def _replace_segment(data, marker, new_body):
    jf = decoder.parse(data, decode_scans=False)
    off, _, length = next(m for m in jf.markers if m[1] == marker)
    seg = bytes((0xFF, marker)) + (len(new_body) + 2).to_bytes(2, "big") + new_body
    return data[:off] + seg + data[off + 2 + length:]


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda d: b"\x89PNG" + d[4:], "no SOI"),
        (lambda d: d[:-2], "no EOI"),
        (lambda d: d[:40], "truncated|no EOI"),
        (lambda d: d[:2] + b"\xff\xd9", "no frame header"),
        (lambda d: d.replace(b"\xff\xc0", b"\xff\xc3", 1), "unsupported frame type"),
        (lambda d: _replace_segment(d, 0xC0, b"\x0c" + _sof_body(d)[1:]), "12-bit"),
        (lambda d: _replace_segment(d, 0xC0, _sof_body(d)[:1] + b"\x00\x00" + _sof_body(d)[3:]), "no rows"),
        (lambda d: _replace_segment(d, 0xC0, _sof_body(d)[:7] + b"\x51" + _sof_body(d)[8:]), "sampling factors"),
        (lambda d: d.replace(b"\xff\xdb", b"\xff\xfe"), "missing quantization table"),
        (lambda d: d.replace(b"\xff\xc4", b"\xff\xfe"), "missing DC table"),
        (lambda d: _drop(d, 0xC0), "scan before frame"),
        (lambda d: _dup(d, 0xC0), "more than one frame"),
        (lambda d: _replace_segment(d, 0xDA, b"\x01\x09\x00\x00\x3f\x00"), "unknown component"),
        (lambda d: _replace_segment(d, 0xDA, _sos_body(d)[:-3] + b"\x01\x3f\x00"), "sequential scan"),
    ],
)
def test_malformed_files_raise(mutate, message):
    with pytest.raises(decoder.JPEGError, match=message):
        decoder.decode(mutate(_good()))


def _body(data, marker):
    jf = decoder.parse(data, decode_scans=False)
    off, _, length = next(m for m in jf.markers if m[1] == marker)
    return data[off + 4: off + 2 + length]


def _sof_body(d):
    return _body(d, 0xC0)


def _sos_body(d):
    return _body(d, 0xDA)


def _drop(data, marker):
    jf = decoder.parse(data, decode_scans=False)
    off, _, length = next(m for m in jf.markers if m[1] == marker)
    return data[:off] + data[off + 2 + length:]


def _dup(data, marker):
    jf = decoder.parse(data, decode_scans=False)
    off, _, length = next(m for m in jf.markers if m[1] == marker)
    seg = data[off: off + 2 + length]
    return data[:off] + seg + seg + data[off + 2 + length:]


def test_progressive_scan_constraints():
    data = encoder.encode(textured(16, 16), 75, "444", progressive=True)
    jf = decoder.parse(data, decode_scans=False)
    sos = [m for m in jf.markers if m[1] == 0xDA]
    off, _, length = sos[1]  # an AC scan of Y: Ss=1
    body = bytearray(data[off + 4: off + 2 + length])
    bad_dc = bytes(body[:-3]) + bytes([0, 5, body[-1]])  # DC scan with Se > 0
    with pytest.raises(decoder.JPEGError, match="Se = 0"):
        decoder.decode(data[:off] + b"\xff\xda" + (len(bad_dc) + 2).to_bytes(2, "big") + bad_dc + data[off + 2 + length:])
    off, _, length = sos[0]  # the interleaved DC scan, turned into an AC scan
    body = data[off + 4: off + 2 + length]
    bad_ac = body[:-3] + bytes([1, 5, body[-1]])
    with pytest.raises(decoder.JPEGError, match="one component|missing AC"):
        decoder.decode(data[:off] + b"\xff\xda" + (len(bad_ac) + 2).to_bytes(2, "big") + bad_ac + data[off + 2 + length:])


def test_corrupt_entropy_data_raises_or_decodes():
    data = bytearray(_good())
    jf = decoder.parse(bytes(data), decode_scans=False)
    off, _, length = next(m for m in jf.markers if m[1] == 0xDA)
    start = off + 2 + length
    rng = np.random.default_rng(0)
    errors = 0
    for _ in range(40):
        bad = bytearray(data)
        for k in rng.integers(start, len(bad) - 2, 4):
            bad[k] = int(rng.integers(0, 255))
        try:
            out = decoder.decode(bytes(bad))
            assert out.shape == (16, 16, 3)
        except decoder.JPEGError:
            errors += 1
    assert errors >= 1


def test_garbage_between_segments_and_fill_bytes_are_tolerated():
    data = _good()
    jf = decoder.parse(data, decode_scans=False)
    off = next(m for m in jf.markers if m[1] == 0xDB)[0]
    patched = data[:off] + b"\x00\x00\xff\xff" + data[off:]
    assert np.array_equal(decoder.decode(patched), decoder.decode(data))
