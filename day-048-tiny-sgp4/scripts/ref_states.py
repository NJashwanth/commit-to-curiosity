"""Propagate every verification case with the reference C++ code (python
sgp4's Satrec) at the same times as Vallado's test driver and write the
states with repr so a Go test can compare them bit for bit.

Usage: python scripts/ref_states.py testdata/SGP4-VER.TLE > testdata/ref_states.txt
Each line: case index, tsince, error code, x y z vx vy vz.
"""
import sys

from sgp4.api import Satrec, WGS72, accelerated

assert accelerated
lines = [l.rstrip("\n") for l in open(sys.argv[1])]
case = 0
for i in range(len(lines) - 1):
    l1, l2 = lines[i], lines[i + 1]
    if not (l1.startswith("1 ") and l2.startswith("2 ")):
        continue
    s = Satrec.twoline2rv(l1, l2[:69], WGS72)
    start, stop, step = (float(f) for f in l2[69:].split())

    def emit(t):
        e, r, v = s.sgp4_tsince(t)
        print(case, repr(t), e, *(repr(x) for x in list(r) + list(v)))
        return e == 0

    if emit(0.0):
        t = start
        ok = True
        while t <= stop:
            if t == start == 0.0:
                t += step
                continue
            if not emit(t):
                ok = False
                break
            t += step
        if ok and t - stop < step - 1e-6:
            emit(stop)
    case += 1
