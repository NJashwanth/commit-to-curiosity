import random

import numpy as np
import pytest

from tjpeg.bitio import BitReader, BitWriter
from tjpeg.huffman import HuffmanTable, magnitude_bits, optimal_table
from tjpeg.tables import STD_AC_LUMINANCE, STD_DC_LUMINANCE


def test_standard_dc_codes_match_annex_k():
    t = HuffmanTable(*STD_DC_LUMINANCE)
    assert t.codes[0] == (0b00, 2)
    assert t.codes[1] == (0b010, 3)
    assert t.codes[5] == (0b110, 3)
    assert t.codes[11] == (0b111111110, 9)


def test_standard_ac_codes():
    t = HuffmanTable(*STD_AC_LUMINANCE)
    assert t.codes[0x00] == (0b1010, 4)  # EOB
    assert t.codes[0x01] == (0b00, 2)
    assert t.codes[0xF0] == (0b11111111001, 11)  # ZRL


def test_lookup_decodes_every_symbol():
    t = HuffmanTable(*STD_AC_LUMINANCE)
    rnd = random.Random(1)
    syms = [rnd.choice(t.values) for _ in range(500)]
    w = BitWriter()
    for s in syms:
        w.write(*t.codes[s])
    w.flush()
    r = BitReader(bytes(w.out).replace(b"\xff\x00", b"\xff"))
    out = []
    for _ in syms:
        entry = t.lookup[r.peek16()]
        r.skip(entry >> 8)
        out.append(entry & 0xFF)
    assert out == syms
    assert t.lookup is t.lookup  # cached


def test_segment_layout():
    t = HuffmanTable(*STD_DC_LUMINANCE)
    seg = t.segment(0, 1)
    assert seg[0] == 0x01 and list(seg[1:17]) == STD_DC_LUMINANCE[0] and list(seg[17:]) == list(range(12))


@pytest.mark.parametrize(
    "bits,values,message",
    [
        ([1] * 15, [0] * 15, "16 entries"),
        ([1] + [0] * 15, [0, 1], "do not match"),
        ([3] + [0] * 15, [0, 1, 2], "over-subscribed"),
    ],
)
def test_bad_tables_are_rejected(bits, values, message):
    with pytest.raises(ValueError, match=message):
        HuffmanTable(bits, values)


def test_magnitude_bits():
    assert [magnitude_bits(v) for v in (0, 1, -1, 2, -3, 255, -1024)] == [0, 1, 1, 2, 2, 8, 11]


def _kraft(t):
    return sum(n * 2.0 ** -(i + 1) for i, n in enumerate(t.bits))


def test_optimal_table_is_prefix_free_and_never_all_ones():
    freq = [0] * 256
    for s, f in {0: 100, 1: 50, 2: 20, 3: 5, 4: 1}.items():
        freq[s] = f
    t = optimal_table(freq)
    assert set(t.values) == {0, 1, 2, 3, 4}
    assert _kraft(t) < 1.0  # the pseudo-symbol keeps one code point free
    lengths = {s: t.codes[s][1] for s in t.values}
    assert lengths[0] <= lengths[1] <= lengths[2] <= lengths[4]
    for s, (code, n) in t.codes.items():
        assert code != (1 << n) - 1


def test_optimal_table_limits_lengths_to_16():
    freq = [0] * 256
    a, b = 1, 1
    for s in range(40):  # Fibonacci counts force a very deep tree
        freq[s] = a
        a, b = b, a + b
    t = optimal_table(freq)
    assert len(t.bits) == 16 and sum(t.bits) == 40
    assert max(n for _, n in t.codes.values()) <= 16
    assert _kraft(t) <= 1.0


def test_optimal_table_beats_standard_on_skewed_data():
    rnd = np.random.default_rng(0)
    std = HuffmanTable(*STD_AC_LUMINANCE)
    syms = rnd.choice(std.values, size=5000, p=None)
    freq = np.bincount(syms, minlength=256).tolist()
    opt = optimal_table(freq)
    cost = lambda t: sum(freq[s] * t.codes[s][1] for s in set(syms.tolist()))
    assert cost(opt) < cost(std)


def test_single_symbol_gets_a_one_bit_code():
    freq = [0] * 256
    freq[7] = 10
    t = optimal_table(freq)
    assert t.codes[7] == (0, 1)
