#!/usr/bin/env python3
"""Times the example programs under twasm's two dispatch loops and under Node's
V8 with only its baseline compiler (Liftoff) and with its optimizing tier.
Best of N wall-clock runs, process startup included (about 40 ms for Node).

    python3 bench/bench.py [--runs N] [--twasm PATH]
"""
import argparse
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

WORKLOADS = [
    ("fib(35), calls", "fib.wasm", "fib", ["35"]),
    ("sieve to 2M, memory", "sieve.wasm", "count_primes", ["2000000"]),
    ("n-body 1M steps, f64", "nbody.wasm", "simulate", ["1000000"]),
    ("sha256 of 16 MB, i32 bits", "sha256.wasm", "sha_a", ["16000000"]),
    ("quicksort 3x200k, call_indirect", "qsort.wasm", "sort_test", ["200000"]),
    ("brainfuck squares", "brainfuck.wasm", "_start", []),
]


def best(cmd, runs):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        times.append(time.perf_counter() - t0)
        if r.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed: {r.stderr.decode()}")
    return min(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--twasm", default="./twasm")
    a = ap.parse_args()
    engines = [
        ("twasm goto", lambda w, f, args: [a.twasm, "run", "--invoke", f, f"examples/{w}", *args]),
        ("twasm switch", lambda w, f, args: [a.twasm, "run", "--dispatch", "switch", "--invoke", f, f"examples/{w}", *args]),
        ("V8 Liftoff", lambda w, f, args: ["node", "--liftoff", "--no-wasm-tier-up", "oracle/run.mjs", f"examples/{w}", "--invoke", f, *args]),
        ("V8 TurboFan", lambda w, f, args: ["node", "--no-liftoff", "oracle/run.mjs", f"examples/{w}", "--invoke", f, *args]),
    ]
    print(f"| workload | {' | '.join(e[0] for e in engines)} | goto vs switch |")
    print("|---|" + "---:|" * (len(engines) + 1))
    for name, wasm, func, args in WORKLOADS:
        t = [best(make(wasm, func, args), a.runs) for _, make in engines]
        cells = " | ".join(f"{x * 1000:.0f} ms" for x in t)
        print(f"| {name} | {cells} | {t[1] / t[0]:.2f}x |", flush=True)


if __name__ == "__main__":
    main()
