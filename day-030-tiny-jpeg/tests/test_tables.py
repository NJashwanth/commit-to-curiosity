import numpy as np

from tjpeg import tables


def test_zigzag_is_a_permutation_with_the_standard_start_and_end():
    zz = tables.ZIGZAG
    assert sorted(zz.tolist()) == list(range(64))
    assert zz[:10].tolist() == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    assert zz[-3:].tolist() == [55, 62, 63]
    assert np.array_equal(zz[tables.UNZIGZAG], np.arange(64))


def test_quality_scaling_matches_libjpeg():
    assert tables.quality_scaling(50) == 100
    assert tables.quality_scaling(75) == 50
    assert tables.quality_scaling(10) == 500
    assert tables.quality_scaling(100) == 0
    assert tables.quality_scaling(0) == 5000  # clamped to 1
    assert tables.quality_scaling(500) == 0  # clamped to 100


def test_scaled_tables_clamp_to_baseline_range():
    lum, chrom = tables.quant_tables(50)
    assert np.array_equal(lum, tables.STD_LUMINANCE_QT)
    assert np.array_equal(chrom, tables.STD_CHROMINANCE_QT)
    assert tables.quant_tables(100)[0].min() == 1
    assert tables.quant_tables(1)[0].max() == 255
    assert tables.scaled_table(tables.STD_LUMINANCE_QT, 1, force_baseline=False).max() == 6050
    assert tables.quant_tables(75)[0][0] == 8


def test_standard_huffman_tables_are_consistent():
    for bits, vals in (
        tables.STD_DC_LUMINANCE,
        tables.STD_DC_CHROMINANCE,
        tables.STD_AC_LUMINANCE,
        tables.STD_AC_CHROMINANCE,
    ):
        assert len(bits) == 16
        assert sum(bits) == len(vals) == len(set(vals))
