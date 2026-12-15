#!/usr/bin/env python3
"""Measures the four collectors on the example programs and writes
bench/results.md. Takes about half an hour; numbers vary by machine.

    python3 bench/run.py            everything
    python3 bench/run.py --quick    skip the minimum heap search
"""
import os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TGC = os.path.join(ROOT, "tgc")
KINDS = ["marksweep", "copy", "compact", "gen"]
EXAMPLES = ["binary-trees", "sort", "hashtable", "nqueens", "cycles", "generators", "cache"]


def ex(name):
    return os.path.join(ROOT, "examples", name + ".scm")


def run(kind, prog, heap, *extra):
    """One run with --stats. Returns a dict, or None if it failed."""
    p = subprocess.run([TGC, "run", "--stats", "--gc", kind, "--heap", heap, *extra, ex(prog)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    s = p.stderr
    num = lambda pat: float(re.search(pat, s).group(1))
    return {
        "time": num(r"run time\s+([\d.]+) s"),
        "gc": num(r"gc time\s+([\d.]+) s"),
        "gcs": int(num(r"collections\s+(\d+)")),
        "max": num(r"max pause ([\d.]+) ms"),
        "p50": num(r"p50 ([\d.]+) ms"),
        "p99": num(r"p99 ([\d.]+) ms"),
        "promoted": num(r"promoted\s+([\d.]+) MiB") if "promoted" in s else 0.0,
        "remembered": int(num(r"(\d+) remembered")) if "remembered" in s else 0,
    }


def best_of(n, *args):
    """Fastest of n runs, so a noisy neighbour counts less."""
    rs = [run(*args) for _ in range(n)]
    if any(r is None for r in rs):
        return None
    return min(rs, key=lambda r: r["time"])


def minheap(prog):
    out = subprocess.run([TGC, "minheap", ex(prog)], capture_output=True, text=True).stdout
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"(\w+)\s+(\d+) KiB", out)}


def main():
    quick = "--quick" in sys.argv
    subprocess.run(["make", "-s", "-C", ROOT, "tgc"], check=True)
    out = ["# tiny-gc results", "",
           "Made by `python3 bench/run.py`. Times are the best of three runs, in seconds, "
           "on one core of the machine that built it; ratios matter more than the numbers.", ""]
    t0 = time.time()
    mins = {}
    if not quick:   # three at a time, before the timed runs
        with ThreadPoolExecutor(3) as pool:
            for prog, m in zip(EXAMPLES, pool.map(minheap, EXAMPLES)):
                mins[prog] = m
                print("minheap", prog, m, flush=True)

    out += ["## Every collector on every example, 128 MiB heap", "",
            "| example | collector | run s | gc s | collections | max pause ms | p99 pause ms |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for prog in EXAMPLES:
        for k in KINDS:
            r = best_of(3, k, prog, "128M")
            if r is None:
                out.append(f"| {prog} | {k} | failed | | | | |")
            else:
                out.append(f"| {prog} | {k} | {r['time']:.2f} | {r['gc']:.3f} | {r['gcs']} | "
                           f"{r['max']:.2f} | {r['p99']:.2f} |")
        print(prog, "done", flush=True)
    out.append("")

    if not quick:
        out += ["## Smallest heap each collector can run each example in (KiB)", "",
                "A heap counts only if the run finishes within 5 times its time in a 256 MiB "
                "heap; just above the true minimum a collector spends nearly all its time collecting.",
                "", "| example | marksweep | copy | compact | gen |", "|---|---:|---:|---:|---:|"]
        for prog in EXAMPLES:
            out.append(f"| {prog} | " + " | ".join(str(mins[prog].get(k, "?")) for k in KINDS) + " |")
        out.append("")

    # Time against heap size, as multiples of the smallest heap any collector
    # managed for binary-trees.
    base = min(mins["binary-trees"].values()) if mins else 8192
    out += [f"## binary-trees: total run time against heap size", "",
            f"Heap as a multiple of {base} KiB, the smallest any collector managed. "
            "A dash means the collector could not run in that heap.", "",
            "| heap | " + " | ".join(KINDS) + " |", "|---|" + "---:|" * len(KINDS)]
    for mult in [1.25, 1.5, 2, 3, 4, 6, 8, 12, 16]:
        heap = f"{int(base * mult)}K"
        cells = []
        for k in KINDS:
            r = best_of(1, k, "binary-trees", heap)
            cells.append("-" if r is None else f"{r['time']:.2f} ({r['gc']:.2f} gc)")
        out.append(f"| {mult}x | " + " | ".join(cells) + " |")
        print("sweep", mult, cells, flush=True)
    out.append("")

    out += ["## gen: nursery size on binary-trees (64 MiB heap)", "",
            "| nursery | run s | gc s | collections | promoted MiB | max pause ms |",
            "|---|---:|---:|---:|---:|---:|"]
    for nur in ["256K", "512K", "1M", "2M", "4M", "8M", "16M", "32M"]:
        r = best_of(3, "gen", "binary-trees", "64M", "--nursery", nur)
        out.append(f"| {nur} | {r['time']:.2f} | {r['gc']:.3f} | {r['gcs']} | "
                   f"{r['promoted']:.1f} | {r['max']:.2f} |" if r else f"| {nur} | failed | | | | |")
    out.append("")

    p = subprocess.run([TGC, "bugs", "--heap", "2M", ex("nqueens")], capture_output=True, text=True)
    out += ["## Planted bugs on nqueens (2 MiB heap)", "",
            "Each collector has one deliberate mistake it can be built with. The plain run is "
            "what a user would see; the second run collects every 50 allocations and checks "
            "the whole heap after each collection.", "", "```", p.stdout.rstrip(), "```", ""]
    out.append(f"Took {time.time() - t0:.0f} s.")
    with open(os.path.join(ROOT, "bench", "results.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote bench/results.md")


if __name__ == "__main__":
    main()
