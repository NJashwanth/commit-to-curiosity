"""Arithmetic in GF(2^8) with the QR code's primitive polynomial x^8+x^4+x^3+x^2+1.

Elements are bytes. Addition is XOR. Multiplication goes through log and
antilog tables built from the generator alpha = 2. Polynomials are lists of
coefficients with the highest degree first, the way the QR spec writes them.
"""

from __future__ import annotations

PRIMITIVE = 0x11D

EXP = [0] * 512
LOG = [0] * 256

_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIMITIVE
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]
del _x, _i


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % 255]


def pow_(a: int, n: int) -> int:
    if a == 0:
        return 0 if n else 1
    return EXP[(LOG[a] * n) % 255]


def inverse(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(256)")
    return EXP[255 - LOG[a]]


def poly_scale(p: list[int], k: int) -> list[int]:
    return [mul(c, k) for c in p]


def poly_add(p: list[int], q: list[int]) -> list[int]:
    n = max(len(p), len(q))
    out = [0] * n
    for i, c in enumerate(p):
        out[i + n - len(p)] = c
    for i, c in enumerate(q):
        out[i + n - len(q)] ^= c
    return out


def poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        la = LOG[a]
        for j, b in enumerate(q):
            if b:
                out[i + j] ^= EXP[la + LOG[b]]
    return out


def poly_eval(p: list[int], x: int) -> int:
    """Horner's rule."""
    y = 0
    for c in p:
        y = mul(y, x) ^ c
    return y


def poly_divmod(dividend: list[int], divisor: list[int]) -> tuple[list[int], list[int]]:
    """Synthetic division for a monic-or-not divisor. Returns (quotient, remainder)."""
    out = list(dividend)
    lead = divisor[0]
    for i in range(len(dividend) - len(divisor) + 1):
        coef = out[i]
        if coef == 0:
            continue
        if lead != 1:
            coef = div(coef, lead)
            out[i] = coef
        for j in range(1, len(divisor)):
            if divisor[j]:
                out[i + j] ^= mul(divisor[j], coef)
    sep = len(dividend) - len(divisor) + 1
    return out[:sep], out[sep:]
