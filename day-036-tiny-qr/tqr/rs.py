"""Reed-Solomon codes over GF(256) as QR codes use them.

A block of k data bytes gets n - k check bytes: the remainder of
data(x) * x^(n-k) divided by the generator g(x) = (x - a^0)(x - a^1)...(x - a^(n-k-1)).
The whole codeword c(x) is then a multiple of g(x), so c(a^i) = 0 for every root.

Decoding follows the textbook path:

1. syndromes S_i = r(a^i); all zero means no errors,
2. Berlekamp-Massey finds the error locator Lambda(x) (seeded with the
   erasure locator when some positions are already known to be bad),
3. a Chien search finds the roots of Lambda, which name the bad positions,
4. Forney's formula gives the error values from the evaluator Omega(x).

With e unknown errors and f erasures it succeeds whenever 2e + f <= n - k.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import gf


class ReedSolomonError(ValueError):
    """The block has more damage than the code can correct."""


_GENERATORS: dict[int, list[int]] = {}


def generator(nsym: int) -> list[int]:
    """g(x) = prod_{i<nsym} (x - a^i), highest degree first, cached."""
    if nsym not in _GENERATORS:
        g = [1]
        for i in range(nsym):
            g = gf.poly_mul(g, [1, gf.EXP[i]])
        _GENERATORS[nsym] = g
    return _GENERATORS[nsym]


def encode(data: list[int] | bytes, nsym: int) -> list[int]:
    """Return the nsym check bytes for data (systematic code: data stays as is)."""
    g = generator(nsym)
    rem = [0] * nsym
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        if factor:
            lf = gf.LOG[factor]
            for j in range(nsym):
                if g[j + 1]:
                    rem[j] ^= gf.EXP[lf + gf.LOG[g[j + 1]]]
    return rem


def syndromes(msg: list[int], nsym: int) -> list[int]:
    return [gf.poly_eval(msg, gf.EXP[i]) for i in range(nsym)]


@dataclass
class DecodeResult:
    data: list[int]
    errors: int  # positions changed that were not given as erasures
    erasures: int
    positions: list[int]  # every corrected position (index into the codeword)


def _berlekamp_massey(synd: list[int], nsym: int, erase_loc: list[int], n_erase: int) -> list[int]:
    """Error-and-erasure locator, coefficients lowest degree first (Blahut's form)."""
    c = list(erase_loc)  # current locator
    b = list(erase_loc)  # locator before the last length change
    length = n_erase
    shift = 1
    last_delta = 1
    for r in range(n_erase, nsym):
        delta = 0
        for j in range(min(len(c), r + 1)):
            delta ^= gf.mul(c[j], synd[r - j])
        if delta == 0:
            shift += 1
            continue
        coef = gf.div(delta, last_delta)
        t = list(c)
        need = len(b) + shift
        if len(c) < need:
            c += [0] * (need - len(c))
        for j, bj in enumerate(b):
            c[j + shift] ^= gf.mul(coef, bj)
        if 2 * length <= r + n_erase:
            length = r + 1 + n_erase - length
            b = t
            last_delta = delta
            shift = 1
        else:
            shift += 1
    c = c[: length + 1] + [0] * max(0, length + 1 - len(c))
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def decode(msg: list[int] | bytes, nsym: int, erasures: list[int] | None = None) -> DecodeResult:
    """Correct msg (data followed by nsym check bytes).

    erasures lists codeword indices known to be unreliable. Raises
    ReedSolomonError when the damage is beyond the code's reach.
    """
    msg = list(msg)
    n = len(msg)
    if n > 255:
        raise ValueError("a GF(256) Reed-Solomon codeword holds at most 255 bytes")
    erasures = sorted(set(erasures or []))
    if len(erasures) > nsym:
        raise ReedSolomonError(f"{len(erasures)} erasures exceed {nsym} check bytes")
    for p in erasures:
        if not 0 <= p < n:
            raise ValueError(f"erasure position {p} outside the codeword")
        msg[p] = 0
    synd = syndromes(msg, nsym)
    if not any(synd):
        return DecodeResult(msg[: n - nsym], 0, len(erasures), list(erasures))

    # Erasure locator: prod (1 - X_j x) with X_j = a^(n-1-pos), lowest degree first.
    erase_loc = [1]
    for p in erasures:
        xj = gf.EXP[n - 1 - p]
        erase_loc = [a ^ gf.mul(xj, b) for a, b in zip(erase_loc + [0], [0] + erase_loc)]

    loc = _berlekamp_massey(synd, nsym, erase_loc, len(erasures))
    n_err = len(loc) - 1
    if 2 * (n_err - len(erasures)) + len(erasures) > nsym:
        raise ReedSolomonError("too many errors to correct")

    # Chien search: position p is bad when Lambda(X_p^-1) == 0.
    positions = []
    for p in range(n):
        xinv = gf.EXP[(255 - (n - 1 - p)) % 255]
        y = 0
        for c in reversed(loc):
            y = gf.mul(y, xinv) ^ c
        if y == 0:
            positions.append(p)
    if len(positions) != n_err:
        raise ReedSolomonError("error locator roots do not match its degree")

    # Forney: Omega(x) = S(x) Lambda(x) mod x^nsym; e_j = X_j * Omega(X_j^-1) / Lambda'(X_j^-1)
    omega = [0] * nsym
    for i in range(nsym):
        acc = 0
        for j in range(min(i + 1, len(loc))):
            acc ^= gf.mul(loc[j], synd[i - j])
        omega[i] = acc
    for p in positions:
        xj = gf.EXP[n - 1 - p]
        xinv = gf.inverse(xj)
        num = 0
        for c in reversed(omega):
            num = gf.mul(num, xinv) ^ c
        den = 0  # formal derivative keeps the odd-degree terms
        for j in range(1, len(loc), 2):
            den ^= gf.mul(loc[j], gf.pow_(xinv, j - 1))
        if den == 0:
            raise ReedSolomonError("zero derivative in Forney's formula")
        msg[p] ^= gf.mul(xj, gf.div(num, den))

    if any(syndromes(msg, nsym)):
        raise ReedSolomonError("correction did not produce a codeword")
    errs = len([p for p in positions if p not in set(erasures)])
    return DecodeResult(msg[: n - nsym], errs, len(erasures), positions)
