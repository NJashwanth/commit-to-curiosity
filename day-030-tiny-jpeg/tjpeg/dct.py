"""8x8 DCTs and quantization.

`fdct_islow` and `idct_islow` are vectorized ports of libjpeg's "islow" integer DCTs
(jfdctint.c and jidctint.c, the Loeffler-Ligtenberg-Moschytz algorithm with 13-bit
fixed-point constants). They are the defaults in libjpeg-turbo, which is why a decoder
using them reproduces Pillow's pixels exactly. `fdct_float` and `idct_float` are the
textbook orthonormal transforms, kept as a reference to test against.
"""

from __future__ import annotations

import numpy as np

CONST_BITS = 13
PASS1_BITS = 2

FIX_0_298631336 = 2446
FIX_0_390180644 = 3196
FIX_0_541196100 = 4433
FIX_0_765366865 = 6270
FIX_0_899976223 = 7373
FIX_1_175875602 = 9633
FIX_1_501321110 = 12299
FIX_1_847759065 = 15137
FIX_1_961570560 = 16069
FIX_2_053119869 = 16819
FIX_2_562915447 = 20995
FIX_3_072711026 = 25172


def _descale(x: np.ndarray, n: int) -> np.ndarray:
    return (x + (1 << (n - 1))) >> n


def _odd_part(t4, t5, t6, t7):
    """The shared odd-part rotation of both islow transforms."""
    z1 = t4 + t7
    z2 = t5 + t6
    z3 = t4 + t6
    z4 = t5 + t7
    z5 = (z3 + z4) * FIX_1_175875602
    t4 = t4 * FIX_0_298631336
    t5 = t5 * FIX_2_053119869
    t6 = t6 * FIX_3_072711026
    t7 = t7 * FIX_1_501321110
    z1 = z1 * -FIX_0_899976223
    z2 = z2 * -FIX_2_562915447
    z3 = z3 * -FIX_1_961570560 + z5
    z4 = z4 * -FIX_0_390180644 + z5
    return t4 + z1 + z3, t5 + z2 + z4, t6 + z2 + z3, t7 + z1 + z4


def _fdct_1d(d, first_pass: bool):
    t0, t7 = d[0] + d[7], d[0] - d[7]
    t1, t6 = d[1] + d[6], d[1] - d[6]
    t2, t5 = d[2] + d[5], d[2] - d[5]
    t3, t4 = d[3] + d[4], d[3] - d[4]
    t10, t13 = t0 + t3, t0 - t3
    t11, t12 = t1 + t2, t1 - t2
    out = [None] * 8
    if first_pass:
        out[0] = (t10 + t11) << PASS1_BITS
        out[4] = (t10 - t11) << PASS1_BITS
        shift = CONST_BITS - PASS1_BITS
    else:
        out[0] = _descale(t10 + t11, PASS1_BITS)
        out[4] = _descale(t10 - t11, PASS1_BITS)
        shift = CONST_BITS + PASS1_BITS
    z1 = (t12 + t13) * FIX_0_541196100
    out[2] = _descale(z1 + t13 * FIX_0_765366865, shift)
    out[6] = _descale(z1 + t12 * -FIX_1_847759065, shift)
    o7, o5, o3, o1 = _odd_part(t4, t5, t6, t7)
    out[7], out[5], out[3], out[1] = (_descale(v, shift) for v in (o7, o5, o3, o1))
    return out


def fdct_islow(blocks: np.ndarray) -> np.ndarray:
    """Forward DCT of level-shifted samples (N, 8, 8) -> coefficients scaled up by 8."""
    x = blocks.astype(np.int64)
    rows = _fdct_1d([x[:, :, k] for k in range(8)], True)  # pass 1 along each row
    x = np.stack(rows, axis=2)
    cols = _fdct_1d([x[:, k, :] for k in range(8)], False)  # pass 2 down each column
    return np.stack(cols, axis=1)


def _idct_1d(s, shift: int):
    z2, z3 = s[2], s[6]
    z1 = (z2 + z3) * FIX_0_541196100
    t2 = z1 + z3 * -FIX_1_847759065
    t3 = z1 + z2 * FIX_0_765366865
    t0 = (s[0] + s[4]) << CONST_BITS
    t1 = (s[0] - s[4]) << CONST_BITS
    t10, t13 = t0 + t3, t0 - t3
    t11, t12 = t1 + t2, t1 - t2
    o0, o1, o2, o3 = _odd_part(s[7], s[5], s[3], s[1])
    return [
        _descale(t10 + o3, shift),
        _descale(t11 + o2, shift),
        _descale(t12 + o1, shift),
        _descale(t13 + o0, shift),
        _descale(t13 - o0, shift),
        _descale(t12 - o1, shift),
        _descale(t11 - o2, shift),
        _descale(t10 - o3, shift),
    ]


def _range_limit_table() -> np.ndarray:
    """libjpeg's IDCT range-limit table, indexed by (value & 1023).

    It clamps value + 128 to 0..255 and wraps very large values the way libjpeg does.
    """
    table = np.empty(1024, dtype=np.int64)
    idx = np.arange(1024)
    table[:] = 255
    table[idx < 128] = idx[idx < 128] + 128
    table[(idx >= 512) & (idx < 896)] = 0
    table[idx >= 896] = idx[idx >= 896] - 896
    return table


RANGE_LIMIT = _range_limit_table()


def idct_islow(coefs: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    """Dequantize and inverse-transform (N, 8, 8) quantized coefficients to uint8 samples."""
    x = coefs.astype(np.int64) * qtable.reshape(8, 8)
    cols = _idct_1d([x[:, k, :] for k in range(8)], CONST_BITS - PASS1_BITS)  # pass 1: columns
    x = np.stack(cols, axis=1)
    rows = _idct_1d([x[:, :, k] for k in range(8)], CONST_BITS + PASS1_BITS + 3)  # pass 2: rows
    x = np.stack(rows, axis=2)
    return RANGE_LIMIT[x & 1023].astype(np.uint8)


def _basis() -> np.ndarray:
    k = np.arange(8)
    c = np.where(k == 0, np.sqrt(1 / 8), np.sqrt(2 / 8))
    return c[:, None] * np.cos((2 * k[None, :] + 1) * k[:, None] * np.pi / 16)


DCT_MATRIX = _basis()


def fdct_float(blocks: np.ndarray) -> np.ndarray:
    """Orthonormal 2-D DCT-II of (N, 8, 8) blocks."""
    return DCT_MATRIX @ blocks.astype(np.float64) @ DCT_MATRIX.T


def idct_float(coefs: np.ndarray) -> np.ndarray:
    """Orthonormal 2-D inverse DCT of (N, 8, 8) blocks."""
    return DCT_MATRIX.T @ coefs.astype(np.float64) @ DCT_MATRIX


def reciprocal(divisor: int) -> tuple[int, int, int]:
    """libjpeg-turbo's compute_reciprocal for 16-bit DCT elements: (multiplier, correction, shift)."""
    b = divisor.bit_length() - 1
    r = 16 + b
    fq, fr = divmod(1 << r, divisor)
    c = divisor // 2
    if fr == 0:  # power of two
        fq >>= 1
        r -= 1
    elif fr <= divisor // 2:
        c += 1
    else:
        fq += 1
    return fq, c, r


def quantize(coefs: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    """Quantize islow DCT output (N, 8, 8) the way libjpeg-turbo does.

    The islow output is 8x too large, so each divisor is 8 * Q. Instead of dividing,
    libjpeg-turbo multiplies by a fixed-point reciprocal with a rounding correction;
    this reproduces that arithmetic exactly (it can differ from plain rounding).
    """
    q = qtable.reshape(8, 8).astype(np.int64)
    params = np.array([[reciprocal(int(d) * 8) for d in row] for row in q], dtype=np.int64)
    fq, corr, shift = params[..., 0], params[..., 1], params[..., 2]
    x = coefs.astype(np.int64)
    mag = (((np.abs(x) + corr) * fq) & 0xFFFFFFFF) >> shift
    return np.where(x < 0, -mag, mag)


def dequantize(coefs: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    return coefs.astype(np.int64) * qtable.reshape(8, 8)
