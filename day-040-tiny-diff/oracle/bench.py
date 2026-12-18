#!/usr/bin/env python3
"""Time tdiff against git diff --no-index on large inputs, and check that
the two print the same hunks while doing it.

  similar : a long code-like file against a lightly edited copy
  shuffled: the same file against a copy with blocks moved around
  unrelated: two independent random files (worst case for Myers, where
            git's cut-off heuristics decide the answer)

Times are wall clock for the whole process, best of --runs.
"""
import argparse, os, random, subprocess, tempfile, time
from git_compare import TDIFF, git_hunks, tdiff_hunks, ALGS

IDENTS = ["user", "item", "count", "total", "name", "value", "data", "result", "index", "node"]


def code_line(rng):
    k = rng.random()
    ind = "    " * rng.randint(0, 3)
    a, b = rng.choice(IDENTS), rng.choice(IDENTS)
    if k < 0.12:
        return ""
    if k < 0.2:
        return ind + "}"
    if k < 0.3:
        return ind + f"if ({a} > {rng.randint(0, 99)}) {{"
    if k < 0.4:
        return ind + "return " + a + ";"
    return ind + f"{a} = {b} + {rng.randint(0, 9999)};"


def edit(rng, lines, rate):
    out = []
    for l in lines:
        r = rng.random()
        if r < rate:
            continue
        if r < 2 * rate:
            out.append(code_line(rng))
            continue
        out.append(l)
        if r > 1 - rate:
            out.extend(code_line(rng) for _ in range(rng.randint(1, 5)))
    return out


def shuffle_blocks(rng, lines, block):
    blocks = [lines[i:i + block] for i in range(0, len(lines), block)]
    for _ in range(len(blocks) // 10):
        i, j = rng.randrange(len(blocks)), rng.randrange(len(blocks))
        blocks[i], blocks[j] = blocks[j], blocks[i]
    return [l for b in blocks for l in b]


def best(cmd, runs):
    t = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True)
        t = min(t, time.perf_counter() - t0)
    return t


def git_cmd(alg, fa, fb):
    cmd = ["git", "-c", "diff.algorithm=myers", "diff", "--no-index", "--no-color"]
    cmd += ["--minimal"] if alg == "minimal" else ["--diff-algorithm=" + alg]
    return cmd + [fa, fb]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines", type=int, default=100000)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=40)
    a = p.parse_args()
    rng = random.Random(a.seed)
    base = [code_line(rng) for _ in range(a.lines)]
    cases = {
        "similar": (base, edit(rng, base, 0.01)),
        "shuffled": (base, edit(rng, shuffle_blocks(rng, base, 50), 0.002)),
        "unrelated": (base[: a.lines // 5], [code_line(rng) for _ in range(a.lines // 5)]),
    }
    tmp = tempfile.mkdtemp()
    fa, fb = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    print(f"{'case':10s} {'algorithm':10s} {'lines':>8s} {'changed':>8s} {'git ms':>8s} {'tdiff ms':>9s}  same")
    for name, (x, y) in cases.items():
        open(fa, "w").write("\n".join(x) + "\n")
        open(fb, "w").write("\n".join(y) + "\n")
        for alg in ALGS:
            same = git_hunks(fa, fb, alg) == tdiff_hunks(fa, fb, alg)
            out = tdiff_hunks(fa, fb, alg)
            changed = sum(1 for l in out.split(b"\n") if l[:1] in (b"+", b"-"))
            tg = best(git_cmd(alg, fa, fb), a.runs)
            tt = best([TDIFF, "--algorithm=" + alg, fa, fb], a.runs)
            print(f"{name:10s} {alg:10s} {len(x) + len(y):8d} {changed:8d} {tg * 1e3:8.0f} {tt * 1e3:9.0f}  {'yes' if same else 'NO'}")


if __name__ == "__main__":
    main()
