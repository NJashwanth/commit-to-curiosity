"""Write a synthetic catalog of element sets spread over the orbit classes
SGP4 has separate code for, for the catalog study (Celestrak's real
catalog was out of reach from the build machine). Seeded, so the same
file comes out every time.

Usage: python scripts/make_catalog.py 20000 > /tmp/catalog.tle
"""
import random
import sys

rng = random.Random(4848)


def checksum(line):
    return sum(int(c) if c.isdigit() else (c == "-") for c in line[:68]) % 10


def exp_field(v):
    if v == 0:
        return " 00000-0"
    sign = "-" if v < 0 else " "
    v = abs(v)
    e = 0
    while v >= 1:
        v /= 10
        e += 1
    while v < 0.1:
        v *= 10
        e -= 1
    m = round(v * 1e5)
    if m >= 100000:
        m //= 10
        e += 1
    return f"{sign}{m:05d}{'-' if e < 0 else '+'}{abs(e)}"


def tle(num, epoch_yy, epoch_day, ndot, bstar, inc, raan, ecc, argp, ma, n):
    nd = f"{ndot:.8f}".replace("0.", ".", 1)
    nd = (" " + nd) if ndot >= 0 else nd.replace("-0.", "-.")
    l1 = f"1 {num:05d}U 00000A   {epoch_yy:02d}{epoch_day:012.8f} {nd:>10s}  00000-0 {exp_field(bstar)} 0  999"
    l2 = f"2 {num:05d} {inc:8.4f} {raan:8.4f} {round(ecc * 1e7):07d} {argp:8.4f} {ma:8.4f} {n:11.8f}    1"
    return l1 + str(checksum(l1)), l2 + str(checksum(l2))


classes = [
    # name, weight, mean motion range (rev/day), eccentricity range
    ("leo", 40, (14.0, 16.4), (0.0, 0.02)),
    ("leo-eccentric", 10, (11.0, 14.0), (0.02, 0.25)),
    ("meo", 8, (2.1, 6.0), (0.0, 0.05)),
    ("gps-like", 6, (1.95, 2.05), (0.0, 0.03)),
    ("molniya", 8, (1.95, 2.06), (0.5, 0.75)),
    ("geo", 12, (0.98, 1.03), (0.0, 0.003)),
    ("gto", 8, (2.2, 3.0), (0.55, 0.75)),
    ("heo", 8, (0.3, 1.8), (0.1, 0.9)),
]
total = sum(c[1] for c in classes)
count = int(sys.argv[1])
num = 1
for name, w, nr, er in classes:
    for _ in range(count * w // total):
        n = rng.uniform(*nr)
        e = rng.uniform(*er)
        inc = rng.choice([rng.uniform(0, 180), rng.uniform(0, 0.5), rng.uniform(50, 100), 63.4 + rng.uniform(-1, 1)])
        bstar = rng.choice([0, rng.uniform(-1e-4, 1e-3), rng.uniform(1e-5, 1e-4)])
        ndot = rng.uniform(-1e-5, 1e-4) if name.startswith("leo") else 0.0
        yy = rng.choice([6, 15, 20, 26])
        l1, l2 = tle(num, yy, rng.uniform(1, 365), ndot, bstar, inc, rng.uniform(0, 360), e,
                     rng.uniform(0, 360), rng.uniform(0, 360), n)
        print(name)
        print(l1)
        print(l2)
        num += 1
