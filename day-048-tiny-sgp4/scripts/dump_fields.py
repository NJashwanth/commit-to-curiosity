"""Dump the fields the reference C++ code (python sgp4's Satrec, which wraps
Vallado's SGP4.cpp) derives from each verification element set, so Go tests
can compare them bit for bit. Floats are written with repr, which round-trips.

Usage: python scripts/dump_fields.py testdata/SGP4-VER.TLE > testdata/ref_fields.json
"""
import json
import sys

from sgp4.api import Satrec, WGS72, accelerated

assert accelerated, "need the C++ extension"
keys = ["epochyr", "epochdays", "jdsatepoch", "ndot", "nddot", "bstar", "inclo",
        "nodeo", "ecco", "argpo", "mo", "no_kozai", "gsto"]
out = []
lines = [l.rstrip("\n") for l in open(sys.argv[1]) if not l.startswith("#")]
for i in range(len(lines) - 1):
    if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
        s = Satrec.twoline2rv(lines[i], lines[i + 1], WGS72)
        rec = {"line1": lines[i], "line2": lines[i + 1][:69]}
        for k in keys:
            rec[k] = repr(getattr(s, k))
        out.append(rec)
json.dump(out, sys.stdout, indent=1)
