import pytest

from tqr import encoder, rs, segments as seg, tables


def test_hello_world_codewords():
    p = encoder.plan("HELLO WORLD", "Q", boost=False)
    assert (p.version, p.level) == (1, "Q")
    assert p.data == [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236]
    p = encoder.plan("HELLO WORLD", "M", boost=False)
    assert p.codewords == p.data + rs.encode(p.data, 10)


def test_boost_raises_level_within_the_version():
    assert encoder.plan("HELLO WORLD", "L").level == "Q"  # 1-H holds only 10 alphanumerics
    assert encoder.plan("HI", "L").level == "H"
    assert encoder.plan("HI", "L", boost=False).level == "L"


def test_version_selection_and_limits():
    assert encoder.plan("1" * 41, "L").version == 1
    assert encoder.plan("1" * 42, "L").version == 2
    assert encoder.plan("x" * 2953, "L").version == 40
    with pytest.raises(encoder.DataTooLong):
        encoder.plan("x" * 2954, "L")
    with pytest.raises(encoder.DataTooLong):
        encoder.plan("x" * 100, "H", version=3)
    assert encoder.plan("abc", "M", version=12).version == 12


@pytest.mark.parametrize(
    "version,level,mode,expected",
    [(1, "L", "numeric", 41), (1, "L", "alphanumeric", 25), (1, "L", "byte", 17), (1, "L", "kanji", 10),
     (1, "H", "numeric", 17), (1, "H", "byte", 7), (10, "M", "byte", 213),
     (40, "L", "numeric", 7089), (40, "L", "alphanumeric", 4296),
     (40, "L", "byte", 2953), (40, "L", "kanji", 1817), (40, "H", "byte", 1273)],
)
def test_capacity_table(version, level, mode, expected):
    assert encoder.capacity(version, level, mode) == expected


def test_padding_and_terminator():
    data = encoder.data_codewords([seg.make_numeric("1")], 1, "H")
    assert len(data) == 9
    assert data[:2] == [0b00010000, 0b00000100]  # mode 0001, count 1 (10 bits), 0001, terminator
    assert data[3:] == [0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11]
    with pytest.raises(encoder.DataTooLong):
        encoder.data_codewords([seg.make_bytes(b"x" * 20)], 1, "H")


def test_interleave_round_trip_every_shape():
    for v in range(1, 41):
        for lvl in tables.LEVELS:
            n = tables.data_codewords(v, lvl)
            data = [(i * 7 + v) % 256 for i in range(n)]
            blocks, ecc, cw = encoder.interleave(data, v, lvl)
            assert len(cw) == tables.total_codewords(v)
            back = encoder.deinterleave(cw, v, lvl)
            assert [b[: len(d)] for b, d in zip(back, blocks)] == blocks
            assert [b[len(d):] for b, d in zip(back, blocks)] == ecc


def test_interleave_order_5q():
    data = list(range(62))
    blocks, _, cw = encoder.interleave(data, 5, "Q")
    assert [len(b) for b in blocks] == [15, 15, 16, 16]
    assert cw[:5] == [0, 15, 30, 46, 1]
    assert cw[60:62] == [45, 61]  # only the long blocks have a 16th byte


def test_inputs_bytes_segments_eci_optimal():
    assert encoder.plan(b"\x00\xff").segments[0].mode is seg.Mode.BYTE
    segs = [seg.make_alphanumeric("AB"), seg.make_numeric("12")]
    assert encoder.plan(segs).segments == segs
    p = encoder.plan("héllo ✓", eci=26)
    assert p.segments[0].mode is seg.Mode.ECI and p.segments[1].num_chars == 10
    assert encoder.plan("abc", eci=3).segments[1].num_chars == 3
    opt = encoder.plan("Order 12345678901234567890 at ABC-STORE", mode="optimal")
    assert len(opt.segments) == 4
    assert encoder.plan("", "L").data[0] == 0  # empty payload is just terminator and padding
