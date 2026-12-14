import random

import numpy as np
import pytest

from conftest import nayuki_matrix, random_text
from tqr import decode, matrix as mx, qr, segments as seg, tables
from tqr.bits import BitBuffer


@pytest.mark.parametrize("seed", range(60))
def test_round_trip_random(seed):
    rnd = random.Random(seed)
    kind = rnd.choice(["numeric", "alphanumeric", "latin", "utf8"])
    text = random_text(rnd, kind, rnd.randint(0, 300))
    q = qr.make(text, rnd.choice("LMQH"), mode=rnd.choice(["auto", "optimal"]))
    d = decode.decode_matrix(q.modules)
    assert d.text == text
    assert (d.version, d.level, d.mask) == (q.version, q.level, q.mask)
    assert d.errors == 0 and not d.mirrored


def test_every_version_round_trips():
    for v in range(1, 41):
        level = "LMQH"[v % 4]
        text = random_text(random.Random(v), "alphanumeric", tables.data_codewords(v, level))
        q = qr.make(text, level, version=v, boost=False)
        assert decode.decode_matrix(q.modules).text == text


def test_kanji_eci_and_bytes():
    q = qr.make("点茗 漢字", mode="optimal")
    assert decode.decode_matrix(q.modules).segments[0][0] == "kanji"
    q = qr.make("Grüße ✓", eci=26)
    d = decode.decode_matrix(q.modules)
    assert d.text == "Grüße ✓" and d.segments[0] == ("eci", "26")
    q = qr.make("Ünïcödé", eci=3)
    assert decode.decode_matrix(q.modules).text == "Ünïcödé"
    q = qr.make(b"\xff\xfe raw")
    assert decode.decode_matrix(q.modules).text == "\xff\xfe raw"


def test_reads_other_encoders():
    rnd = random.Random(2)
    for _ in range(10):
        text = random_text(rnd, "latin", rnd.randint(1, 120))
        m = nayuki_matrix(text, "M", qr.make(text, "M", boost=False).version, rnd.randrange(8))
        assert decode.decode_matrix(m).text == text
    segno = pytest.importorskip("segno")
    for text in ["a", "HELLO", "segno pads with an extra zero byte here", "1234567890" * 9]:
        s = segno.make(text, error="Q", micro=False)
        m = np.array([list(r) for r in s.matrix], np.uint8)
        assert decode.decode_matrix(m).text == text


def test_flipped_modules_are_corrected():
    rnd = random.Random(4)
    q = qr.make("error correction at level H survives a lot", "H", boost=False)
    _, function = mx.function_layout(q.version)
    data = np.argwhere(~function)
    damaged = q.modules.copy()
    for r, c in data[rnd.sample(range(len(data)), 20)]:
        damaged[r, c] ^= 1
    d = decode.decode_matrix(damaged)
    assert d.text == q.plan.segments[0].text and d.errors > 0


def test_burst_damage_needs_the_right_level():
    text = "a 12x12 module blot"
    for level, survives in (("L", False), ("H", True)):
        q = qr.make(text, level, version=4, mask=0, boost=False)
        m = q.modules.copy()
        m[12:24, 12:24] = 1
        if survives:
            assert decode.decode_matrix(m).text == text
        else:
            with pytest.raises(decode.DecodeError):
                decode.decode_matrix(m)


def test_erasures_from_the_sampler_double_the_reach():
    q = qr.make("erasures", "L", version=2, mask=1, boost=False)
    _, function = mx.function_layout(2)
    order = mx.data_order(2, function)
    m = q.modules.copy()
    unc = np.zeros_like(m, bool)
    nsym = tables.ECC_PER_BLOCK["L"][2]  # 10 check bytes: 5 errors or 10 erasures
    for k in range(8):  # wreck 8 codewords
        for r, c in order[k * 8 : k * 8 + 8]:
            m[r, c] ^= 1
            unc[r, c] = True
    with pytest.raises(decode.DecodeError):
        decode.decode_matrix(m)
    d = decode.decode_matrix(m, unc)
    assert d.text == "erasures" and d.erasures == 8 and nsym == 10


def test_wrong_uncertainty_falls_back_to_plain_correction():
    q = qr.make("hints", "M", version=1, mask=2, boost=False)
    m = q.modules.copy()
    m[20, 20] ^= 1
    unc = np.ones_like(m, bool)  # every codeword "uncertain": too many to use
    assert decode.decode_matrix(m, unc).text == "hints"
    order = mx.data_order(1)
    unc = np.zeros_like(m, bool)
    for r, c in order[8 * 10 : 8 * 15]:  # wrong hints, under the limit
        unc[r, c] = True
    assert decode.decode_matrix(m, unc).text == "hints"


def test_format_and_version_damage():
    q = qr.make("x" * 200, "M", mask=5, boost=False)
    assert q.version >= 7
    m = q.modules.copy()
    a, b = mx.format_positions(q.size)
    for p in a[:3] + b[:3]:
        m[p] ^= 1
    tr, bl = mx.version_positions(q.size)
    for p in tr[:3]:
        m[p] ^= 1
    for p in bl[:9]:
        m[p] ^= 1
    d = decode.decode_matrix(m)
    assert d.text == "x" * 200 and d.format_distance == 3
    far = next(v for v in range(1 << 15) if min(bin(v ^ c).count("1") for c in mx.ALL_FORMATS) >= 4)
    for positions in (a, b):
        for i, p in enumerate(positions):
            m[p] = (far >> i) & 1
    with pytest.raises(decode.DecodeError):
        decode.read_format(m)


def test_unreadable_version_blocks_fall_back_to_size():
    q = qr.make("y" * 200, "L", boost=False)
    m = q.modules.copy()
    for p in sum(mx.version_positions(q.size), []):
        m[p] ^= 1 if hash(p) % 2 else 0
    for p in mx.version_positions(q.size)[0][:6] + mx.version_positions(q.size)[1][:6]:
        m[p] ^= 1
    assert decode.decode_matrix(m).text == "y" * 200


def test_mirrored_symbol():
    q = qr.make("mirror, mirror")
    d = decode.decode_matrix(q.modules.T)
    assert d.text == "mirror, mirror" and d.mirrored
    with pytest.raises(decode.DecodeError):
        decode.decode_matrix(np.zeros((22, 22), np.uint8))
    with pytest.raises(decode.DecodeError):
        decode.read_codewords(q.modules, q.version + 1, 0)


def _stream(*parts):
    bb = BitBuffer()
    for v, n in parts:
        bb.append_bits(v, n)
    bb.append_bits(0, -len(bb) % 8)
    return bytes(bb.to_bytes())


def test_parse_special_modes():
    data = _stream((0b0011, 4), (0x1234, 16), (0b0101, 4), (0b1001, 4), (7, 8),
                   (0b0111, 4), (0b10000000, 8), (26, 8), (0b0100, 4), (1, 8), (65, 8))
    segs = decode.parse_segments(data, 1)
    assert [k for k, _ in segs] == ["structured-append", "fnc1", "fnc1", "eci", "byte"]
    assert segs[3] == ("eci", "26") and segs[4] == ("byte", "A")
    three = _stream((0b0111, 4), (0b110, 3), (26, 21), (0, 4))
    assert decode.parse_segments(three, 1) == [("eci", "26")]


@pytest.mark.parametrize(
    "parts",
    [
        [(0b0111, 4), (0b11100000, 8)],  # bad ECI designator
        [(0b0111, 4), (99, 8)],  # unknown ECI
        [(0b1111, 4)],  # unknown mode
        [(0b0001, 4), (1, 10), (15, 4)],  # numeric 15 in one digit
        [(0b0001, 4), (3, 10), (1000, 10)],  # three digits worth 1000
        [(0b0010, 4), (2, 9), (2025, 11)],  # alnum pair out of range
        [(0b0010, 4), (1, 9), (50, 6)],  # alnum char out of range
        [(0b0100, 4), (200, 8)],  # count runs past the data
    ],
)
def test_parse_errors(parts):
    with pytest.raises(decode.DecodeError):
        decode.parse_segments(_stream(*parts), 1)


def test_bad_format_and_sizes():
    with pytest.raises(decode.DecodeError):
        decode.read_version(np.zeros((30, 30), np.uint8))
    assert decode._byte_text("é".encode("latin-1"), None) == "é"
    assert decode._byte_text(b"\x93\x5f", "shift_jis") == "点"
    assert seg.kanji_code(decode._kanji_char(0x1AAA)) == 0x1AAA


def test_version_block_that_disagrees_with_size():
    q = qr.make("z" * 200, "L", boost=False)
    m = q.modules.copy()
    other = mx.version_bits(q.version + 1)
    for positions in mx.version_positions(q.size):
        for i, p in enumerate(positions):
            m[p] = (other >> i) & 1
    assert decode.read_version(m) == q.version + 1
    with pytest.raises(decode.DecodeError):
        decode.decode_matrix(m, try_mirror=False)
