import pytest

from tqr import tables


def test_sizes():
    assert tables.size(1) == 21 and tables.size(40) == 177
    assert tables.version_for_size(57) == 10
    for bad in (20, 22, 181):
        with pytest.raises(ValueError):
            tables.version_for_size(bad)


def test_checks():
    with pytest.raises(ValueError):
        tables.check_version(0)
    with pytest.raises(ValueError):
        tables.check_version(41)
    with pytest.raises(ValueError):
        tables.check_level("X")


@pytest.mark.parametrize(
    "version,expected",
    [(1, []), (2, [6, 18]), (7, [6, 22, 38]), (14, [6, 26, 46, 66]), (32, [6, 34, 60, 86, 112, 138]),
     (36, [6, 24, 50, 76, 102, 128, 154]), (40, [6, 30, 58, 86, 114, 142, 170])],
)
def test_alignment_positions_match_spec_annex_e(version, expected):
    assert tables.alignment_positions(version) == expected


def test_codeword_totals_from_the_spec():
    # Table 1 of ISO/IEC 18004: total codewords and remainder bits
    assert [tables.total_codewords(v) for v in (1, 2, 6, 7, 14, 21, 40)] == [26, 44, 172, 196, 581, 1156, 3706]
    assert [tables.remainder_bits(v) for v in (1, 2, 6, 7, 14, 21, 28, 35)] == [0, 7, 7, 0, 3, 4, 3, 0]


def test_blocks_add_up_for_every_version_and_level():
    for v in range(1, 41):
        for lvl in tables.LEVELS:
            sizes, ecc = tables.block_sizes(v, lvl)
            assert len(sizes) == tables.NUM_BLOCKS[lvl][v]
            assert sum(sizes) == tables.data_codewords(v, lvl)
            assert sum(sizes) + ecc * len(sizes) == tables.total_codewords(v)
            assert max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes)
            assert sizes[0] + ecc <= 255


def test_spot_blocks():
    assert tables.block_sizes(5, "Q") == ([15, 15, 16, 16], 18)
    assert tables.block_sizes(1, "H") == ([9], 17)
