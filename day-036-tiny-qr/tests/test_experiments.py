import random

from tqr import experiments as ex, qr, render


def test_random_cases_cover_the_alphabets():
    rnd = random.Random(1)
    texts = [ex.random_case(rnd, 30) for _ in range(40)]
    assert {lvl for _, lvl in texts} == set("LMQH")
    assert all(1 <= len(t) <= 30 for t, _ in texts)


def test_verify_small():
    r = ex.verify(cases=8, seed=3)
    assert r["identical_qrcodegen"] == r["self_decode"] == r["zxing_reads_ours"] == r["ours_reads_segno"] == 8
    assert r["missing"] == []


def test_robustness_and_damage_small():
    r = ex.robustness(per_kind=1, seed=2)
    assert set(r["rows"]) == set(ex.DISTORTIONS)
    assert r["rows"]["clean"]["tiny-qr"] == 1
    d = ex.damage(trials=2, fractions=(0.02, 0.5), version=3)
    assert d["table"][("H", 0.02)][0] == 1.0
    assert d["table"][("L", 0.5)][0] == 0.0


def test_distortions_and_png():
    rnd = random.Random(0)
    assert ex.distortion("clean", rnd) == {}
    assert "tilt" in ex.distortion("perspective", rnd)
    data = ex.png_bytes(render.to_image(qr.make("x").modules))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_bench_rows():
    rows = ex.bench(repeats=1)
    assert [r["version"] for r in rows] == [1, 10, 25, 40]
