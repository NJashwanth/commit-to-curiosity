#!/usr/bin/env python3
"""Runs every example circuit through tspice and ngspice and compares them.

Each analysis card is run on its own. tspice writes its .print table as CSV;
ngspice gets the same netlist with a .control block that writes the same
vectors with wrdata (transients resampled onto the tstep grid with
linearize, the same grid tspice prints). The error of each vector is the
largest difference, relative to the vector's range in ngspice.

Usage: python3 oracle/compare.py [example.cir ...]   (needs ngspice on PATH)
"""
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TSPICE = os.path.join(ROOT, "tspice")
ANALYSES = (".op", ".dc", ".tran", ".ac")
# Small-signal and bias results should agree to roundoff. A DC sweep through a
# high-gain region agrees to SPICE's own reltol (1e-3); a transient to a few
# tenths of a percent, since each simulator picks its own timesteps. For an
# oscillator a small difference in the startup shifts every later edge, so
# there the steady-state period is compared instead of the waveform.
LIMIT = {"op": 1e-6, "dc": 1e-3, "ac": 1e-6, "tran": 5e-3}
PERIOD_LIMIT = 1e-3


def lines_of(path):
    with open(path) as f:
        return f.read().splitlines()


def card(line):
    return line.strip().lower().split()[0] if line.strip() else ""


def split_by_analysis(lines):
    """One deck per analysis card, with the other analysis cards removed."""
    decks = []
    for i, line in enumerate(lines):
        if i > 0 and card(line) in ANALYSES:
            keep = [l for j, l in enumerate(lines) if j == i or j == 0 or card(l) not in ANALYSES]
            decks.append((card(line)[1:], keep))
    return decks


def tspice_table(deck, workdir):
    path = os.path.join(workdir, "deck.cir")
    with open(path, "w") as f:
        f.write("\n".join(deck) + "\n")
    out = os.path.join(workdir, "ts.csv")
    run = subprocess.run([TSPICE, "run", path, "--csv", out], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError("tspice failed: " + run.stderr.strip())
    with open(out) as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    data = [[float(v) for v in r] for r in rows[1:]]
    return names, data


def ngspice_expr(name, kind):
    # tspice's v(x) in AC is the magnitude; ngspice's is complex.
    if kind == "ac" and re.match(r"^[vi]\(", name):
        return name[0] + "m" + name[1:]
    return name


def ngspice_table(deck, kind, names, workdir):
    body = [l for l in deck if card(l) not in (".end", ".print", ".plot")]
    out = os.path.join(workdir, "ng.txt")
    vecs = " ".join(ngspice_expr(n, kind) for n in names)
    ctrl = [".control", "set units=degrees", "set wr_singlescale", "set wr_vecnames", "run"]
    if kind == "tran":
        ctrl.append("linearize " + vecs)
    ctrl += ["wrdata " + out + " " + vecs, ".endc", ".end"]
    path = os.path.join(workdir, "ng.cir")
    with open(path, "w") as f:
        f.write("\n".join(body + ctrl) + "\n")
    run = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError("ngspice wrote nothing: " + (run.stderr or run.stdout).strip()[-300:])
    with open(out) as f:
        rows = [l.split() for l in f.read().splitlines() if l.strip()]
    return [[float(v) for v in r] for r in rows[1:]]


def rising_crossings(t, v):
    level = 0.5 * (max(v) + min(v))
    out = []
    for k in range(1, len(v)):
        if v[k - 1] < level <= v[k]:
            out.append(t[k - 1] + (level - v[k - 1]) * (t[k] - t[k - 1]) / (v[k] - v[k - 1]))
    return out


def steady_period(t, v):
    """Mean of the last three periods, or None if it doesn't oscillate."""
    c = rising_crossings(t, v)
    return (c[-1] - c[-4]) / 3 if len(c) >= 5 else None


def compare(path):
    results = []
    for kind, deck in split_by_analysis(lines_of(path)):
        with tempfile.TemporaryDirectory() as tmp:
            names, ts = tspice_table(deck, tmp)
            ng = ngspice_table(deck, kind, names, tmp)
        if kind == "op":
            ng = [[0.0] + ng[0][-len(names):]]
        n = min(len(ts), len(ng))
        for c, name in enumerate(names):
            a = [ts[k][c + 1] for k in range(n)]
            b = [ng[k][c + 1] for k in range(n)]
            span = max(b) - min(b)
            scale = max(span, max(abs(v) for v in b), 1e-12)
            err = max(abs(x - y) for x, y in zip(a, b)) / scale
            note = ""
            if kind == "tran" and err > LIMIT[kind]:
                t = [ts[k][0] for k in range(n)]
                pa, pb = steady_period(t, a), steady_period(t, b)
                if pa and pb:
                    err = abs(pa - pb) / pb
                    note = f"period {pa * 1e12:.1f} ps vs {pb * 1e12:.1f} ps"
            results.append((kind, name, n, err, len(ts) == len(ng), note))
    return results


def main(argv):
    if not shutil.which("ngspice"):
        print("ngspice is not on the PATH; install it to run the comparison")
        return 1
    if not os.path.exists(TSPICE):
        print("build tspice first: make tspice")
        return 1
    files = argv[1:] or sorted(
        os.path.join(ROOT, "examples", f) for f in os.listdir(os.path.join(ROOT, "examples")) if f.endswith(".cir"))
    failed = 0
    print(f"{'example':22} {'analysis':8} {'vector':12} {'points':>7} {'error':>10}")
    for path in files:
        for kind, name, n, err, same, note in compare(path):
            ok = err <= (PERIOD_LIMIT if note else LIMIT[kind]) and same
            failed += not ok
            flag = "" if ok else ("  <-- grids differ" if not same else "  <-- over limit")
            extra = f"  ({note})" if note else ""
            print(f"{os.path.basename(path)[:-4]:22} {kind:8} {name:12} {n:7d} {err:10.2e}{extra}{flag}")
    print(f"\n{failed} vectors over the limit (op and ac {LIMIT['op']:.0e}, dc {LIMIT['dc']:.0e}, "
          f"tran {LIMIT['tran']:.0e} of the signal range, oscillator period {PERIOD_LIMIT:.0e})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
