"""Correctly rounded reference values for crmath's tests, computed with
mpmath at 200 bits, plus what this machine's C library (glibc, through
Python's math module) returns for the same arguments.

Usage: python scripts/crmath_ref.py > testdata/crmath_ref.txt
Each line: function, arguments, correct result, glibc result (all repr).
"""
import math
import random

import mpmath

mpmath.mp.prec = 200
rng = random.Random(48)


def rnd(v):
    # mpmath rounds to nearest even when converting to a Python float
    return float(mpmath.mpf(v))


rows = []
for i in range(4000):
    scale = [1e-6, 1, 7, 100, 1e4, 3e5][i % 6]
    x = (rng.random() * 2 - 1) * scale
    rows.append(("sin", (x,), rnd(mpmath.sin(x)), math.sin(x)))
    rows.append(("cos", (x,), rnd(mpmath.cos(x)), math.cos(x)))
    y = (rng.random() * 2 - 1) * [1e-3, 1, 1e3][i % 3]
    rows.append(("atan2", (x, y), rnd(mpmath.atan2(x, y)), math.atan2(x, y)))
    b = rng.random() * [0.01, 1, 2, 50, 1e4][i % 5] + 1e-12
    e = [4.0, 3.5, 2 / 3, 1.5, -2 / 3, rng.random() * 6 - 3, rng.random() * 0.5][i % 7]
    rows.append(("pow", (b, e), rnd(mpmath.power(b, e)), math.pow(b, e)))
for f, args, good, libc in rows:
    print(f, *(repr(a) for a in args), repr(good), repr(libc))
