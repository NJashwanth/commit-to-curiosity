import pytest

from tqr import gf


def test_tables_cover_every_nonzero_element_once():
    assert sorted(gf.EXP[:255]) == list(range(1, 256))
    assert gf.EXP[8] == 0x1D  # x^8 = x^4 + x^3 + x^2 + 1
    for a in range(1, 256):
        assert gf.EXP[gf.LOG[a]] == a


def test_field_axioms_on_samples():
    for a in range(0, 256, 7):
        for b in range(0, 256, 11):
            assert gf.mul(a, b) == gf.mul(b, a)
            if b:
                assert gf.mul(gf.div(a, b), b) == a
        if a:
            assert gf.mul(a, gf.inverse(a)) == 1
    for a, b, c in [(3, 7, 200), (91, 255, 2), (17, 33, 65)]:
        assert gf.mul(a, b ^ c) == gf.mul(a, b) ^ gf.mul(a, c)


def test_carryless_multiply_matches_schoolbook():
    def slow(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            a <<= 1
            if a & 0x100:
                a ^= gf.PRIMITIVE
            b >>= 1
        return r

    for a in range(256):
        for b in (0, 1, 2, 3, 29, 128, 255, a):
            assert gf.mul(a, b) == slow(a, b)


def test_pow_and_zero_rules():
    assert gf.pow_(2, 255) == 1
    assert gf.pow_(0, 0) == 1 and gf.pow_(0, 5) == 0
    assert gf.pow_(3, 4) == gf.mul(gf.mul(3, 3), gf.mul(3, 3))
    assert gf.div(0, 9) == 0
    with pytest.raises(ZeroDivisionError):
        gf.div(5, 0)
    with pytest.raises(ZeroDivisionError):
        gf.inverse(0)


def test_polynomials():
    p, q = [1, 2, 3], [5, 0, 7, 1]
    prod = gf.poly_mul(p, q)
    quot, rem = gf.poly_divmod(prod, p)
    assert gf.poly_add(gf.poly_mul(quot, p), rem)[-len(prod):] == prod
    assert not any(rem)
    for x in (0, 1, 2, 77):
        assert gf.poly_eval(prod, x) == gf.mul(gf.poly_eval(p, x), gf.poly_eval(q, x))
    assert gf.poly_add([1], [1, 1]) == [1, 0]
    assert gf.poly_scale([1, 2], 3) == [3, 6]
    quot, rem = gf.poly_divmod(gf.poly_mul([4, 9], [3, 1]), [3, 1])  # non-monic divisor
    assert quot == [4, 9] and rem == [0]
