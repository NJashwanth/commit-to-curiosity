#!/usr/bin/env python3
"""Cross-check tsat against CaDiCaL and MiniSat (via python-sat).

Generates random 3-SAT instances with `tsat gen`, solves each with tsat,
CaDiCaL 1.5.3 and MiniSat 2.2, compares answers, checks every tsat model
and replays every tsat UNSAT proof with `tsat check`. Prints a timing table.

    pip install python-sat
    cargo build --release
    python3 scripts/oracle.py [--count 40] [--n 150]
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

from pysat.formula import CNF
from pysat.solvers import Cadical153, Minisat22

HERE = os.path.dirname(os.path.abspath(__file__))
TSAT = os.path.join(HERE, "..", "target", "release", "tsat")


def run(args):
    return subprocess.run([TSAT] + args, capture_output=True, text=True)


def model_from(out):
    lits = []
    for line in out.splitlines():
        if line.startswith("v "):
            lits += [int(x) for x in line[2:].split()]
    return [l for l in lits if l != 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--ratio", type=float, default=4.26)
    args = ap.parse_args()
    m = round(args.n * args.ratio)
    totals = {"tsat": 0.0, "cadical": 0.0, "minisat": 0.0}
    answers = {True: 0, False: 0}
    with tempfile.TemporaryDirectory() as d:
        for seed in range(1, args.count + 1):
            path = os.path.join(d, f"r{seed}.cnf")
            proof = os.path.join(d, f"r{seed}.drat")
            with open(path, "w") as f:
                f.write(run(["gen", "random", str(args.n), str(m), "--seed", str(seed)]).stdout)
            t = time.perf_counter()
            r = run(["solve", path, "--proof", proof])
            totals["tsat"] += time.perf_counter() - t
            ours = {10: True, 20: False}[r.returncode]
            cnf = CNF(from_file=path)
            for name, cls in (("cadical", Cadical153), ("minisat", Minisat22)):
                with cls(bootstrap_with=cnf.clauses) as s:
                    t = time.perf_counter()
                    theirs = s.solve()
                    totals[name] += time.perf_counter() - t
                if theirs != ours:
                    sys.exit(f"seed {seed}: tsat says {ours}, {name} says {theirs}")
            if ours:
                model = set(model_from(r.stdout))
                if not all(any(l in model for l in c) for c in cnf.clauses):
                    sys.exit(f"seed {seed}: tsat model does not satisfy the formula")
            else:
                c = run(["check", path, proof])
                if "s VERIFIED" not in c.stdout:
                    sys.exit(f"seed {seed}: proof rejected\n{c.stdout}")
            answers[ours] += 1
    print(f"{args.count} random 3-SAT formulas, n={args.n}, m={m}: "
          f"{answers[True]} SAT, {answers[False]} UNSAT, all answers agree, "
          f"all models valid, all {answers[False]} proofs verified")
    for name, secs in totals.items():
        print(f"  {name:8s} {secs:8.3f} s total")


if __name__ == "__main__":
    main()
