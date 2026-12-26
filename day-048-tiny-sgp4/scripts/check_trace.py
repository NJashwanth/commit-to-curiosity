"""Check each elementary function call in a trace written by
TestTraceDifferingStates against glibc (Python's math module) and a
200-bit mpmath value, and print the calls where glibc and crmath differ.

Usage: TSGP_TRACE=/tmp/trace.txt go test ./sgp4 -run TraceDiffering
       python scripts/check_trace.py /tmp/trace.txt
"""
import math
import sys

import mpmath

mpmath.mp.prec = 200
funcs = {
    "sin": (math.sin, mpmath.sin, 1),
    "cos": (math.cos, mpmath.cos, 1),
    "atan2": (math.atan2, mpmath.atan2, 2),
    "pow": (math.pow, mpmath.power, 2),
}
seen = set()
cur = ""
for line in open(sys.argv[1]):
    f = line.split()
    if f[0] == "#":
        cur = line.strip()
        continue
    libc, exact, n = funcs[f[0]]
    args = [float(x) for x in f[1:1 + n]]
    mine = float(f[1 + n])
    g = libc(*args)
    if g == mine or (f[0], tuple(args)) in seen:
        continue
    seen.add((f[0], tuple(args)))
    good = float(exact(*args))
    verdict = "glibc misrounds" if good == mine else "crmath misrounds"
    print(f"{cur}: {f[0]}{tuple(args)} glibc {g!r} crmath {mine!r} exact {good!r}: {verdict}")
