"""Checks tiny-delaunay against independent references.

1. Predicates against exact rational arithmetic (Python Fractions) on
   near-degenerate inputs, alongside plain numpy floats.
2. Triangulations against qhull (scipy.spatial.Delaunay) and Shewchuk's
   Triangle (the `triangle` package): identical triangle sets on points in
   general position, and every tool's output run through `tdel check` on
   hostile inputs.

Usage: python scripts/oracle.py [--big]   (needs numpy, scipy, triangle)
"""

import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import numpy as np
import scipy
import triangle
from scipy.spatial import Delaunay

HERE = os.path.dirname(os.path.abspath(__file__))
TDEL = os.path.join(HERE, "..", "target", "release", "tdel")
TMP = tempfile.mkdtemp(prefix="tdel-oracle-")


def tdel(*args):
    out = subprocess.run([TDEL, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return out.stdout


def sign(x):
    return (x > 0) - (x < 0)


def exact_orient(a, b, c):
    a, b, c = [(Fraction(p[0]), Fraction(p[1])) for p in (a, b, c)]
    return sign((a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]))


def exact_incircle(a, b, c, d):
    a, b, c, d = [(Fraction(p[0]), Fraction(p[1])) for p in (a, b, c, d)]
    adx, ady = a[0] - d[0], a[1] - d[1]
    bdx, bdy = b[0] - d[0], b[1] - d[1]
    cdx, cdy = c[0] - d[0], c[1] - d[1]
    al, bl, cl = adx * adx + ady * ady, bdx * bdx + bdy * bdy, cdx * cdx + cdy * cdy
    return sign(al * (bdx * cdy - cdx * bdy) + bl * (cdx * ady - adx * cdy) + cl * (adx * bdy - bdx * ady))


def naive_orient(a, b, c):
    return sign((a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]))


def naive_incircle(a, b, c, d):
    adx, ady = a[0] - d[0], a[1] - d[1]
    bdx, bdy = b[0] - d[0], b[1] - d[1]
    cdx, cdy = c[0] - d[0], c[1] - d[1]
    al, bl, cl = adx * adx + ady * ady, bdx * bdx + bdy * bdy, cdx * cdx + cdy * cdy
    return sign(al * (bdx * cdy - cdx * bdy) + bl * (cdx * ady - adx * cdy) + cl * (adx * bdy - bdx * ady))


def check_predicates(rng, n=20000):
    lines, cases = [], []
    for k in range(n):
        if k % 2 == 0:
            # c on (or a few ulps off) the line through a and b, wide exponents
            s = 2.0 ** rng.integers(-30, 30)
            a = rng.uniform(-1, 1, 2) * s
            b = rng.uniform(-1, 1, 2) * s
            t = rng.uniform(-1, 2)
            c = a + t * (b - a)
            c = np.array([np.nextafter(c[0], c[0] + rng.choice([-1, 1]) * np.inf) if rng.random() < 0.5 else c[0], c[1]])
            pts = [tuple(map(float, p)) for p in (a, b, c)]
            lines.append("o " + " ".join(repr(x) for p in pts for x in p))
            cases.append(("o", pts))
        else:
            # four points on (or a few ulps off) a circle
            cx, cy, r = rng.uniform(-1e3, 1e3), rng.uniform(-1e3, 1e3), 10.0 ** rng.uniform(-6, 3)
            th = np.sort(rng.uniform(0, 2 * np.pi, 4))
            pts = [(float(cx + r * np.cos(t)), float(cy + r * np.sin(t))) for t in th]
            if rng.random() < 0.5:
                pts[3] = (float(np.nextafter(pts[3][0], np.inf)), pts[3][1])
            lines.append("i " + " ".join(repr(x) for p in pts for x in p))
            cases.append(("i", pts))
    path = os.path.join(TMP, "pred.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    got = [int(x) for x in tdel("predicates", path).split()]
    stats = {"o": [0, 0, 0], "i": [0, 0, 0]}  # total, tdel wrong, naive wrong
    for (kind, pts), g in zip(cases, got):
        e = exact_orient(*pts) if kind == "o" else exact_incircle(*pts)
        nv = naive_orient(*pts) if kind == "o" else naive_incircle(*pts)
        st = stats[kind]
        st[0] += 1
        st[1] += g != e
        st[2] += nv != e
    print("predicates against Fractions on near-degenerate inputs")
    for kind, name in (("o", "orient2d"), ("i", "incircle")):
        t, w, nw = stats[kind]
        print(f"  {name:9} {t} cases: tdel wrong {w}, plain floats wrong {nw} ({100 * nw / t:.1f}%)")
    return stats["o"][1] + stats["i"][1] == 0


def canon(tris):
    t = np.sort(np.asarray(tris, dtype=np.int64), axis=1)
    return t[np.lexsort((t[:, 2], t[:, 1], t[:, 0]))]


def gen(kind, n, seed=1):
    path = os.path.join(TMP, f"{kind}-{n}.bin")
    tdel("gen", kind, str(n), "--seed", str(seed), "--out", path)
    return path, np.fromfile(path, dtype="<f8").reshape(-1, 2)


def ours(path, algo):
    out = os.path.join(TMP, f"ours-{algo}.bin")
    rep = tdel("tri", path, "--algo", algo, "--out", out)
    secs = float(rep.split("time")[1].split()[0])
    return np.fromfile(out, dtype="<u4").reshape(-1, 3), secs


def check_file(path, tris, name):
    tpath = os.path.join(TMP, f"{name}.bin")
    np.ascontiguousarray(tris, dtype="<u4").tofile(tpath)
    return tdel("check", path, tpath, "--orient").strip()


def run_qhull(pts):
    t = time.perf_counter()
    d = Delaunay(pts)
    return d.simplices, time.perf_counter() - t


def run_triangle(pts):
    t = time.perf_counter()
    d = triangle.triangulate({"vertices": pts}, "Q")
    return d["triangles"], time.perf_counter() - t


def diff_count(a, b):
    sa = {tuple(t) for t in a.tolist()}
    sb = {tuple(t) for t in b.tolist()}
    return len(sa - sb)


def compare(sizes):
    print(f"\nsame triangles as qhull (scipy {scipy.__version__}) and Triangle on points in general position")
    ok = True
    for kind in ("uniform", "normal", "clusters", "circle-jitter"):
        for n in sizes:
            # qhull is quadratic on cocircular points: 20,000 of them take 40 s
            if kind == "circle-jitter" and n > 10_000:
                continue
            path, pts = gen(kind, n, seed=n % 97 + 3)
            mine = canon(ours(path, "inc")[0])
            dc = canon(ours(path, "dc")[0])
            qt = run_qhull(pts)[0]
            q = canon(qt)
            tr = canon(run_triangle(pts)[0])
            same = [np.array_equal(mine, x) for x in (dc, tr)]
            ok &= all(same)
            qsame = np.array_equal(mine, q)
            note = ""
            if not qsame:
                verdict = check_file(path, qt, "q")
                note = f" ({diff_count(q, mine)} triangles differ; tdel check on qhull: {verdict[:60]})"
            print(f"  {kind:14} {n:>9}  {len(mine):>9} triangles  dc {same[0]}  Triangle {same[1]}  qhull {qsame}{note}")
    return ok


def hostile():
    print("\nevery tool's output through tdel check (exact) on hostile inputs")
    for kind, n in (("grid", 10_000), ("grid-rot", 10_000), ("circle", 5_000), ("circle-jitter", 5_000), ("ulp-grid", 10_000)):
        path, pts = gen(kind, n)
        res = {}
        res["tdel inc"] = check_file(path, ours(path, "inc")[0], "a")
        res["tdel dc"] = check_file(path, ours(path, "dc")[0], "b")
        try:
            res["qhull"] = check_file(path, run_qhull(pts)[0], "c")
        except Exception as e:  # qhull may refuse degenerate input
            res["qhull"] = f"error: {str(e).splitlines()[0]}"
        res["Triangle"] = check_file(path, run_triangle(pts)[0], "d")
        print(f"  {kind} ({n} points)")
        for k, v in res.items():
            short = v if len(v) < 110 else v[:107] + "..."
            print(f"    {k:9} {short}")


def bench(n):
    print(f"\ntriangulation time in seconds (best of 3; qhull once)")
    print(f"  {'kind':18} {'tdel inc':>9} {'tdel dc':>9} {'Triangle':>9} {'qhull':>9}")
    for kind, m in (("uniform", n), ("normal", n), ("grid", n), ("circle", 10_000)):
        path, pts = gen(kind, m)
        best = lambda f: min(f() for _ in range(3))
        a = best(lambda: ours(path, "inc")[1])
        b = best(lambda: ours(path, "dc")[1])
        c = best(lambda: run_triangle(pts)[1])
        d = run_qhull(pts)[1]
        print(f"  {kind + ' ' + format(m, ','):18} {a:9.3f} {b:9.3f} {c:9.3f} {d:9.3f}")


def main():
    big = "--big" in sys.argv
    rng = np.random.default_rng(42)
    ok = check_predicates(rng)
    ok &= compare([10, 100, 1000, 10_000, 100_000] + ([1_000_000] if big else []))
    hostile()
    bench(1_000_000 if big else 100_000)
    print("\nall agree" if ok else "\nDISAGREEMENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
