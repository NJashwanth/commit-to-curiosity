import numpy as np
import pytest

from tjpeg import dct
from tjpeg.tables import quant_tables


def test_float_dct_is_orthonormal_and_invertible(rng):
    assert np.allclose(dct.DCT_MATRIX @ dct.DCT_MATRIX.T, np.eye(8))
    x = rng.normal(0, 50, (10, 8, 8))
    assert np.allclose(dct.idct_float(dct.fdct_float(x)), x)


def test_islow_fdct_is_eight_times_the_true_dct(rng):
    x = rng.integers(-128, 128, (200, 8, 8))
    approx = dct.fdct_islow(x) / 8
    exact = dct.fdct_float(x)
    assert np.abs(approx - exact).max() < 1.0


def test_constant_block_has_only_dc():
    x = np.full((1, 8, 8), 10)
    c = dct.fdct_islow(x)
    assert c[0, 0, 0] == 10 * 64
    assert np.count_nonzero(c) == 1


def test_islow_idct_matches_float_within_one(rng):
    q = np.ones(64, dtype=np.int64)
    coefs = np.rint(dct.fdct_float(rng.integers(-128, 128, (200, 8, 8)))).astype(np.int64)
    out = dct.idct_islow(coefs, q).astype(np.int64)
    ref = np.clip(np.rint(dct.idct_float(coefs)) + 128, 0, 255)
    assert np.abs(out - ref).max() <= 1


def test_idct_range_limit_clamps_and_wraps_like_libjpeg():
    t = dct.RANGE_LIMIT
    assert t[0] == 128 and t[127] == 255 and t[200] == 255
    assert t[1023] == 127 and t[1024 - 128] == 0 and t[600] == 0
    q = np.ones(64, dtype=np.int64)
    big = np.zeros((2, 8, 8), dtype=np.int64)
    big[0, 0, 0] = 8 * 300  # DC far above white
    big[1, 0, 0] = -8 * 300
    out = dct.idct_islow(big, q)
    assert np.all(out[0] == 255) and np.all(out[1] == 0)


def test_reciprocal_matches_rounding_division_for_typical_values():
    for d in (8, 16, 24, 88, 400, 2040):
        fq, c, r = dct.reciprocal(d)
        for t in range(0, 4000, 7):
            assert ((t + c) * fq) >> r == (t + d // 2) // d


def test_reciprocal_branches():
    assert dct.reciprocal(16) == (1 << 15, 8, 19)  # power of two
    fq, c, r = dct.reciprocal(24)
    assert (fq, c) == (43691, 12)  # fraction above 0.5 rounds the multiplier up
    fq, c, r = dct.reciprocal(56)
    assert c == 29  # fraction below 0.5 bumps the correction


def test_quantize_rounds_symmetrically():
    q = np.ones(64, dtype=np.int64) * 2  # divisor 16
    x = np.zeros((1, 8, 8), dtype=np.int64)
    x[0, 0, :4] = [24, -24, 23, -23]
    assert dct.quantize(x, q)[0, 0, :4].tolist() == [2, -2, 1, -1]
    assert np.all(dct.dequantize(np.full((1, 8, 8), 3), np.full(64, 5)) == 15)


@pytest.mark.parametrize("quality", [10, 75, 95])
def test_transform_quantize_round_trip_error_shrinks_with_quality(rng, quality):
    lum, _ = quant_tables(quality)
    x = rng.integers(0, 256, (64, 8, 8))
    coefs = dct.quantize(dct.fdct_islow(x - 128), lum)
    back = dct.idct_islow(coefs, lum).astype(np.int64)
    err = np.abs(back - x).mean()
    assert err < {10: 50, 75: 15, 95: 5}[quality]
