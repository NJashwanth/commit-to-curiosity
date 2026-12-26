"""Propagate every element set of a catalog with the reference C++ code
(python sgp4 2.27's Satrec) at fixed times and write the states as raw
little-endian float64 records for cmd/catstudy: for each satellite and
each time, the error code followed by x y z vx vy vz. Also times the C++
on the whole catalog.

Usage: python scripts/ref_catalog.py /tmp/catalog.tle /tmp/catalog.ref
"""
import struct
import sys
import time

import numpy as np
from sgp4.api import Satrec, SatrecArray, WGS72, accelerated

assert accelerated
TIMES = [-1440.0, 0.0, 90.0, 1440.0, 4320.0, 10080.0, 43200.0, 525960.0, 3652500.0]
lines = open(sys.argv[1]).read().splitlines()
sats = []
for i in range(len(lines) - 1):
    if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
        sats.append(Satrec.twoline2rv(lines[i], lines[i + 1], WGS72))
with open(sys.argv[2], "wb") as f:
    for s in sats:
        for t in TIMES:
            e, r, v = s.sgp4_tsince(t)
            f.write(struct.pack("<7d", float(e), *r, *v))

# speed: the near-earth satellites with 2026 epochs, at 20 instants in
# 2026, propagated as one array (no Python in the loop)
near = [s for s in sats if s.jdsatepoch > 2461040 and s.method == "n"]
arr = SatrecArray(near)
jd = 2461041.5 + np.arange(20) * 18.25
fr = np.zeros(20)
arr.sgp4(jd, fr)  # warm up
start = time.perf_counter()
reps = 5
for _ in range(reps):
    e, r, v = arr.sgp4(jd, fr)
elapsed = time.perf_counter() - start
n = reps * len(near) * len(jd)
print(f"C++ SatrecArray: {len(near)} near-earth satellites x {len(jd)} instants, "
      f"{elapsed / n * 1e9:.0f} ns per propagation", file=sys.stderr)
