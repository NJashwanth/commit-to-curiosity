import random

import numpy as np
import pytest

from conftest import nayuki_matrix, random_text
from tqr import matrix as mx, qr, tables


def test_format_bits_known_values():
    assert format(mx.format_bits("L", 4), "015b") == "110011000101111"
    assert format(mx.format_bits("M", 0), "015b") == "101010000010010"
    assert format(mx.format_bits("H", 7), "015b") == "000100000111011"
    assert len(mx.ALL_FORMATS) == 32


def test_version_bits_known_values():
    assert format(mx.version_bits(7), "018b") == "000111110010010100"
    assert format(mx.version_bits(40), "018b") == "101000110001101001"
    assert len(mx.ALL_VERSIONS) == 34


def test_bch_codes_have_large_distance():
    fmts = list(mx.ALL_FORMATS)
    assert min(bin(a ^ b).count("1") for i, a in enumerate(fmts) for b in fmts[i + 1:]) == 7
    vers = list(mx.ALL_VERSIONS)
    assert min(bin(a ^ b).count("1") for i, a in enumerate(vers) for b in vers[i + 1:]) == 8


@pytest.mark.parametrize("version", range(1, 41))
def test_data_modules_match_geometry(version):
    m, f = mx.function_layout(version)
    assert int((~f).sum()) == tables.raw_data_modules(version)
    order = mx.data_order(version)
    assert len(order) == tables.raw_data_modules(version)
    assert len({tuple(p) for p in order}) == len(order)
    n = tables.size(version)
    assert m[n - 8, 8] == 1  # the dark module
    assert m[0, 0] == 1 and m[1, 1] == 0 and m[3, 3] == 1  # finder rings
    assert list(m[6, 8:n - 8]) == [1 - (i % 2) for i in range(n - 16)]  # timing


def test_zigzag_starts_bottom_right_and_skips_timing_column():
    order = mx.data_order(1)
    assert order[:4].tolist() == [[20, 20], [20, 19], [19, 20], [19, 19]]
    assert 6 not in set(order[:, 1].tolist())


def test_masks_match_their_formulas():
    r, c = 4, 9
    expected = [(r + c) % 2 == 0, r % 2 == 0, c % 3 == 0, (r + c) % 3 == 0,
                (r // 2 + c // 3) % 2 == 0, (r * c) % 2 + (r * c) % 3 == 0,
                ((r * c) % 2 + (r * c) % 3) % 2 == 0, ((r + c) % 2 + (r * c) % 3) % 2 == 0]
    assert [bool(mx.mask_array(k, 21)[r, c]) for k in range(8)] == expected


def test_format_information_is_written_twice():
    q = qr.make("HELLO WORLD", "Q", mask=6, boost=False)
    a, b = mx.format_positions(q.size)
    first = sum(int(q.modules[p]) << i for i, p in enumerate(a))
    second = sum(int(q.modules[p]) << i for i, p in enumerate(b))
    assert first == second == mx.format_bits("Q", 6)


@pytest.mark.parametrize("seed", range(80))
def test_identical_to_nayuki_qrcodegen(seed):
    rnd = random.Random(seed)
    kind = rnd.choice(["numeric", "alphanumeric", "latin", "utf8"])
    level = rnd.choice("LMQH")
    text = random_text(rnd, kind, rnd.randint(1, 400))
    version = qr.make(text, level, boost=False).version
    mask = rnd.randrange(8)
    ours = qr.make(text, level, version=version, mask=mask, boost=False)
    assert np.array_equal(ours.modules, nayuki_matrix(text, level, version, mask))


@pytest.mark.parametrize("version", [7, 21, 32, 40])
def test_identical_to_nayuki_at_large_versions(version):
    text = "x" * (tables.data_codewords(version, "H") - 3)
    ours = qr.make(text, "H", version=version, mask=3, boost=False)
    assert np.array_equal(ours.modules, nayuki_matrix(text, "H", version, 3))


def test_penalty_rules_on_small_cases():
    stripes = np.zeros((6, 6), np.uint8)
    stripes[:, ::2] = 1
    n1, n2, n3, n4 = mx.penalty(stripes)
    assert n1 == 6 * 4  # six columns of six: 3 + 1 each
    assert n2 == 0 and n4 == 0
    solid = np.ones((5, 5), np.uint8)
    assert mx.penalty(solid) == (30, 48, 0, 100)
    finder_like = np.array([[1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0]], np.uint8)
    assert mx._finder_like_penalty(finder_like) == 40
    assert mx._finder_like_penalty(np.array([[1, 1, 0, 1, 1, 1, 0, 1, 1]], np.uint8)) == 0


def test_penalty_matches_segno_scoring():
    se = pytest.importorskip("segno.encoder")
    rnd = random.Random(7)
    for _ in range(30):
        q = qr.make(random_text(rnd, "latin", rnd.randint(1, 200)), rnd.choice("LMQH"), mask=rnd.randrange(8))
        rows = [bytearray(r) for r in q.modules]
        assert mx.penalty(q.modules) == se.mask_scores(rows, q.size, q.size)


def test_auto_mask_is_lowest_penalty():
    q = qr.make("https://github.com/NJashwanth/commit-to-curiosity")
    totals = [sum(p) for p in q.penalties]
    assert len(totals) == 8 and totals[q.mask] == min(totals)
    with pytest.raises(ValueError):
        qr.make("x", mask=8)


def test_build_matrix_matches_make():
    q = qr.make("tiny-qr", "Q", mask=2)
    assert np.array_equal(qr.build_matrix(q.plan.codewords, q.version, q.level, 2), q.modules)
