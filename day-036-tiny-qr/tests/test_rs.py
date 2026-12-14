import random

import pytest

from tqr import gf, rs

HELLO_DATA = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
HELLO_ECC = [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]


def test_hello_world_1m_check_bytes():
    # the worked example everyone checks against ("HELLO WORLD", version 1-M)
    assert rs.encode(HELLO_DATA, 10) == HELLO_ECC
    assert rs.encode(bytes(HELLO_DATA), 10) == HELLO_ECC


def test_generator_roots_and_cache():
    g = rs.generator(7)
    assert len(g) == 8 and g[0] == 1
    for i in range(7):
        assert gf.poly_eval(g, gf.EXP[i]) == 0
    assert rs.generator(7) is g


def test_codeword_is_multiple_of_generator():
    rnd = random.Random(3)
    data = [rnd.randrange(256) for _ in range(40)]
    cw = data + rs.encode(data, 18)
    assert rs.syndromes(cw, 18) == [0] * 18
    assert not any(gf.poly_divmod(cw, rs.generator(18))[1])


def test_clean_block_passes_through():
    cw = HELLO_DATA + HELLO_ECC
    r = rs.decode(cw, 10)
    assert r.data == HELLO_DATA and r.errors == 0 and r.positions == []


@pytest.mark.parametrize("seed", range(300))
def test_random_errors_and_erasures_up_to_capacity(seed):
    rnd = random.Random(seed)
    nsym = rnd.randint(2, 30)
    k = rnd.randint(1, 255 - nsym)
    data = [rnd.randrange(256) for _ in range(k)]
    cw = data + rs.encode(data, nsym)
    f = rnd.randint(0, nsym)
    e = (nsym - f) // 2
    pos = rnd.sample(range(len(cw)), e + f)
    bad = list(cw)
    for p in pos:
        bad[p] ^= rnd.randrange(1, 256)
    r = rs.decode(bad, nsym, erasures=pos[:f])
    assert r.data == data
    assert r.errors == e and r.erasures == f
    assert sorted(set(r.positions) | set(pos[:f])) == sorted(r.positions) or f == 0


def test_erasures_double_the_reach():
    rnd = random.Random(9)
    data = [rnd.randrange(256) for _ in range(30)]
    cw = data + rs.encode(data, 10)
    bad = list(cw)
    for p in range(10):
        bad[p] ^= 0x5A
    with pytest.raises(rs.ReedSolomonError):
        rs.decode(bad, 10)  # ten unknown errors: twice the limit
    assert rs.decode(bad, 10, erasures=list(range(10))).data == data


def test_erased_position_that_was_fine():
    data = list(range(20))
    cw = data + rs.encode(data, 6)
    r = rs.decode(cw, 6, erasures=[3])
    assert r.data == data and r.errors == 0


def test_beyond_capacity_is_reported():
    rnd = random.Random(5)
    raised = 0
    for _ in range(200):
        data = [rnd.randrange(256) for _ in range(50)]
        bad = data + rs.encode(data, 10)
        for p in rnd.sample(range(60), 6):
            bad[p] ^= rnd.randrange(1, 256)
        try:
            out = rs.decode(bad, 10)
            assert out.data != data  # a rare miscorrection is never the original
        except rs.ReedSolomonError:
            raised += 1
    assert raised >= 195


def test_argument_checks():
    with pytest.raises(ValueError):
        rs.decode([0] * 256, 10)
    with pytest.raises(ValueError):
        rs.decode([0] * 20, 4, erasures=[25])
    with pytest.raises(rs.ReedSolomonError):
        rs.decode([0] * 20, 4, erasures=[0, 1, 2, 3, 4])


def test_matches_reedsolo_when_installed():
    reedsolo = pytest.importorskip("reedsolo")
    rnd = random.Random(11)
    for _ in range(50):
        nsym = rnd.randint(2, 30)
        data = bytes(rnd.randrange(256) for _ in range(rnd.randint(1, 120)))
        assert rs.encode(data, nsym) == list(reedsolo.RSCodec(nsym).encode(data))[len(data):]
