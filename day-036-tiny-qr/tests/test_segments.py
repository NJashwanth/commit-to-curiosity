import itertools
import random

import pytest

from tqr import segments as seg
from tqr.bits import BitBuffer, BitReader


def test_bitbuffer_and_reader():
    bb = BitBuffer()
    bb.append_bits(5, 3)
    bb.append_bits(0x1F, 5)
    assert bb.to_bytes() == [0b10111111]
    with pytest.raises(ValueError):
        bb.append_bits(4, 2)
    bb.append_bits(1, 1)
    with pytest.raises(ValueError):
        bb.to_bytes()
    r = BitReader([0xA5, 0x0F])
    assert r.read(4) == 0xA and r.read(8) == 0x50 and r.remaining == 4
    with pytest.raises(EOFError):
        r.read(5)


def test_count_bits_by_version_group():
    assert [seg.Mode.NUMERIC.count_bits(v) for v in (1, 9, 10, 26, 27, 40)] == [10, 10, 12, 12, 14, 14]
    assert [seg.Mode.BYTE.count_bits(v) for v in (9, 10)] == [8, 16]
    assert seg.Mode.KANJI.count_bits(40) == 12


def test_numeric_packing():
    s = seg.make_numeric("01234567")  # 012 345 67 -> 10 + 10 + 7 bits
    assert s.num_chars == 8 and len(s.data) == 27
    assert "".join(map(str, s.data)) == "000000110001010110011000011"
    assert len(seg.make_numeric("1").data) == 4
    with pytest.raises(ValueError):
        seg.make_numeric("12a")


def test_alphanumeric_packing():
    s = seg.make_alphanumeric("AC-42")
    assert "".join(map(str, s.data)) == "00111001110" "11100111001" "000010"
    with pytest.raises(ValueError):
        seg.make_alphanumeric("lower")


def test_kanji_packing_matches_spec_examples():
    # ISO/IEC 18004 7.4.6: U+70B9 is 0x935F -> 0xD9F, U+8317 is 0xE4AA -> 0x1AAA
    assert seg.kanji_code("点") == 0xD9F
    assert seg.kanji_code("茗") == 0x1AAA
    assert seg.kanji_code("a") is None and seg.kanji_code("€") is None
    assert seg.kanji_code("ｱ") is None  # half-width katakana is one byte in Shift JIS
    assert len(seg.make_kanji("点茗").data) == 26
    with pytest.raises(ValueError):
        seg.make_kanji("x")


def test_eci_designators():
    assert len(seg.make_eci(26).data) == 8
    assert "".join(map(str, seg.make_eci(1000).data))[:2] == "10" and len(seg.make_eci(1000).data) == 16
    assert len(seg.make_eci(500_000).data) == 24
    for bad in (-1, 1_000_000):
        with pytest.raises(ValueError):
            seg.make_eci(bad)


def test_single_segment_mode_choice():
    assert seg.single_segment("0042").mode is seg.Mode.NUMERIC
    assert seg.single_segment("HELLO WORLD").mode is seg.Mode.ALPHANUMERIC
    assert seg.single_segment("Hello").mode is seg.Mode.BYTE
    assert seg.single_segment("日本").mode is seg.Mode.KANJI
    s = seg.single_segment("héllo ✓")
    assert s.mode is seg.Mode.BYTE and s.num_chars == len("héllo ✓".encode("utf-8"))
    assert seg.single_segment("café").num_chars == 4  # Latin-1 fits
    assert seg.single_segment("42", "byte").mode is seg.Mode.BYTE
    with pytest.raises(ValueError):
        seg.single_segment("x", "morse")


def test_segment_too_long_for_count_field():
    s = seg.make_numeric("1" * 1024)
    assert s.bit_length(1) == 1 << 30 and s.bit_length(10) < 5000


def _brute_force_bits(text, version):
    """Try every assignment of modes to characters (only for short text)."""
    best = None
    makers = {
        "N": seg.make_numeric, "A": seg.make_alphanumeric,
        "B": lambda t: seg.make_bytes(t.encode(seg.text_bytes(text)[1]), t), "K": seg.make_kanji,
    }
    for assign in itertools.product("NABK", repeat=len(text)):
        try:
            segs = [makers[m](text[i : i + len(list(g))]) for i, m, g in _runs(assign)]
        except ValueError:
            continue
        bits = seg.total_bits(segs, version)
        best = bits if best is None else min(best, bits)
    return best


def _runs(assign):
    i = 0
    for m, g in itertools.groupby(assign):
        g = list(g)
        yield i, m, g
        i += len(g)


@pytest.mark.parametrize("seed", range(40))
def test_optimal_segmentation_matches_brute_force(seed):
    rnd = random.Random(seed)
    alphabet = "0123456789AZ$ az日"
    text = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 7)))
    for version in (1, 10, 27):
        segs = seg.optimal_segments(text, version)
        assert "".join(s.text for s in segs) == text
        assert seg.total_bits(segs, version) == _brute_force_bits(text, version)


def test_optimal_beats_single_mode_on_mixed_text():
    text = "Order 12345678901234567890 at ABC-STORE"
    segs = seg.optimal_segments(text, 1)
    assert [s.mode.name for s in segs] == ["BYTE", "NUMERIC", "BYTE", "ALPHANUMERIC"]
    assert seg.total_bits(segs, 1) < seg.total_bits([seg.single_segment(text)], 1)
    assert seg.optimal_segments("", 1) == []
    no_kanji = seg.optimal_segments("日本1", 1, kanji=False)
    assert all(s.mode is not seg.Mode.KANJI for s in no_kanji)
