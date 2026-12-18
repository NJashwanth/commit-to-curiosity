#!/usr/bin/env python3
"""Check tdiff apply and tdiff merge against GNU patch and git.

  patch : for random pairs, GNU patch must turn A into B with tdiff's patch,
          tdiff apply must turn A into B with git's patch, and both must
          agree on a file that has drifted (lines added at the top and
          with -F 0 and -F 2)
  merge : for random three-way merges, tdiff merge must print exactly what
          `git merge-file -p` prints and report the same conflict count,
          in the default style and in --diff3 style
"""
import argparse, os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from git_compare import random_text, mutate, join, TDIFF  # noqa: E402


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def patch_mode(args):
    rng = random.Random(args.seed)
    tmp = tempfile.mkdtemp()
    p = lambda n: os.path.join(tmp, n)
    ok = {"gnu patch applies tdiff's patch": 0, "tdiff applies git's patch": 0, "gnu patch and tdiff agree on a drifted file": 0}
    drift_tried = refused = 0
    for t in range(args.n):
        a = random_text(rng, rng.randint(1, args.max_lines))
        b = mutate(rng, a, rng.choice([0.05, 0.15]))
        A, B = join(a, rng), join(b, rng)
        open(p("a"), "w").write(A)
        open(p("b"), "w").write(B)
        mine = run([TDIFF, p("a"), p("b")]).stdout
        open(p("mine.patch"), "wb").write(mine)
        gitp = run(["git", "diff", "--no-index", "--no-color", p("a"), p("b")]).stdout
        open(p("git.patch"), "wb").write(gitp)
        # GNU patch with tdiff's patch
        open(p("work"), "w").write(A)
        r = run(["patch", "-s", "-o", p("out"), p("work"), p("mine.patch")])
        if r.returncode == 0 and open(p("out")).read() == B or (not mine and A == B):
            ok["gnu patch applies tdiff's patch"] += 1
        # tdiff with git's patch
        r = run([TDIFF, "apply", p("a"), p("git.patch")])
        if r.returncode == 0 and r.stdout.decode() == B:
            ok["tdiff applies git's patch"] += 1
        # drifted target: lines added at the top
        if mine:
            drift_tried += 1
            extra = "\n".join(f"added {i}" for i in range(rng.randint(1, 8))) + "\n"
            open(p("drift"), "w").write(extra + A)
            g = run(["patch", "-s", "-F", str(args.fuzz), "-r", "-", "-o", p("gout"), p("drift"), p("mine.patch")])
            m = run([TDIFF, "apply", "--fuzz=" + str(args.fuzz), p("drift"), p("mine.patch")])
            both = g.returncode == 0 and m.returncode == 0 and open(p("gout")).read() == m.stdout.decode()
            neither = g.returncode != 0 and m.returncode != 0
            if both or neither:
                ok["gnu patch and tdiff agree on a drifted file"] += 1
                refused += neither
    for k, v in ok.items():
        n = drift_tried if "drifted" in k else args.n
        print(f"patch: {k}: {v}/{n}")
    print(f"(fuzz {args.fuzz}: both refused {refused} drifted files, where a hunk at the top of the file must stay at the top)")
    return all(v == (drift_tried if "drifted" in k else args.n) for k, v in ok.items())


def merge_mode(args):
    rng = random.Random(args.seed)
    tmp = tempfile.mkdtemp()
    p = lambda n: os.path.join(tmp, n)
    res = {}
    shown = 0
    conflicts = 0
    for t in range(args.n):
        o = random_text(rng, rng.randint(1, args.max_lines))
        a = mutate(rng, o, rng.choice([0.05, 0.15]))
        b = mutate(rng, o, rng.choice([0.05, 0.15]))
        nl = rng.random() < 0.9
        for name, lines in (("o", o), ("a", a), ("b", b)):
            open(p(name), "w").write("\n".join(lines) + ("\n" if nl and lines else ""))
        for style in ([], ["--diff3"]):
            g = run(["git", "merge-file", "-p", *style, "-L", "ours", "-L", "base", "-L", "theirs", p("a"), p("o"), p("b")])
            m = run([TDIFF, "merge", *style, "-L", "ours", "-L", "base", "-L", "theirs", p("a"), p("o"), p("b")])
            key = "diff3" if style else "merge"
            n, same = res.get(key, (0, 0))
            hit = g.stdout == m.stdout and g.returncode == m.returncode
            res[key] = (n + 1, same + hit)
            if not style and g.returncode > 0:
                conflicts += 1
            if not hit and shown < args.show:
                shown += 1
                print(f"--- mismatch #{t} {key}: git exit {g.returncode}, tdiff exit {m.returncode}")
                print("git:\n" + g.stdout.decode()[:1500] + "\ntdiff:\n" + m.stdout.decode()[:1500])
    for k, (n, same) in res.items():
        print(f"merge-file {k:5s}: {same}/{n} identical output and conflict count")
    print(f"({conflicts} of {args.n} merges had conflicts)")
    return all(n == s for n, s in res.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["patch", "merge"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-lines", type=int, default=40)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--fuzz", type=int, default=0)
    a = ap.parse_args()
    sys.exit(0 if (patch_mode(a) if a.mode == "patch" else merge_mode(a)) else 1)


if __name__ == "__main__":
    main()
