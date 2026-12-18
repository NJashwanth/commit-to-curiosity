#!/usr/bin/env python3
"""Compare tdiff's hunks with git's, byte for byte.

  random  : generated pairs built to have many equal-cost choices
  history : every modified text file in a git repository's history
            (old blob against new blob)
  trees   : every file that differs between two directory trees
            (for example two releases of a project)
  space   : random pairs whose lines differ only in spaces and tabs,
            under -w, -b and --ignore-space-at-eol

Only the hunks are compared (everything from the first "@@"), since the
file headers name paths and blob ids.
"""
import argparse, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
TDIFF = os.path.join(HERE, "..", "target", "release", "tdiff")
ALGS = ["myers", "minimal", "patience", "histogram"]


def git_hunks(a, b, alg, heuristic=True, extra=()):
    cmd = ["git", "-c", "diff.algorithm=myers", "-c", "core.autocrlf=false",
           "diff", "--no-index", "--no-color", "--no-ext-diff", "--no-textconv",
           "--indent-heuristic" if heuristic else "--no-indent-heuristic", *extra]
    cmd += ["--minimal"] if alg == "minimal" else ["--diff-algorithm=" + alg]
    out = subprocess.run(cmd + [a, b], capture_output=True).stdout
    i = out.find(b"\n@@ ")
    return out[i + 1:] if i >= 0 else b""


def tdiff_hunks(a, b, alg, heuristic=True, extra=()):
    cmd = [TDIFF, "--hunks", "--algorithm=" + alg, *extra]
    if not heuristic:
        cmd.append("--no-indent-heuristic")
    return subprocess.run(cmd + [a, b], capture_output=True).stdout


WORDS = ["{", "}", "", "return x;", "x += 1;", "if (x) {", "} else {", "foo();", "bar();", "// note", "end"]


def random_text(rng, n):
    lines = []
    for _ in range(n):
        w = rng.choice(WORDS)
        lines.append("    " * rng.randint(0, 2) + w if w else "")
    return lines


def mutate(rng, lines, rate):
    out = []
    for l in lines:
        r = rng.random()
        if r < rate:
            continue
        if r < 2 * rate:
            out.append(rng.choice(WORDS))
        out.append(l)
        if r > 1 - rate:
            out.extend(random_text(rng, rng.randint(1, 4)))
    if rng.random() < 0.3:
        out.extend(random_text(rng, rng.randint(1, 3)))
    return out


def join(lines, rng):
    s = "\n".join(lines)
    if lines and rng.random() < 0.85:
        s += "\n"
    return s


def random_mode(args):
    rng = random.Random(args.seed)
    tmp = tempfile.mkdtemp()
    fa, fb = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    stats = {(alg, h): [0, 0] for alg in ALGS for h in (True, False)}
    shown = 0
    for t in range(args.n):
        a = random_text(rng, rng.randint(0, args.max_lines))
        b = mutate(rng, a, rng.choice([0.05, 0.15, 0.4]))
        open(fa, "w").write(join(a, rng))
        open(fb, "w").write(join(b, rng))
        for alg in ALGS:
            for h in (True, False):
                g = git_hunks(fa, fb, alg, h)
                m = tdiff_hunks(fa, fb, alg, h)
                stats[(alg, h)][0] += 1
                if g == m:
                    stats[(alg, h)][1] += 1
                elif shown < args.show:
                    shown += 1
                    print(f"--- mismatch #{t} {alg} heuristic={h}")
                    print(open(fa).read(), "=====", open(fb).read(), sep="\n")
                    print("git:\n" + g.decode(errors="replace"))
                    print("tdiff:\n" + m.decode(errors="replace"))
    for (alg, h), (n, ok) in stats.items():
        print(f"random {alg:9s} indent-heuristic={'on ' if h else 'off'}: {ok}/{n} identical")
    return all(ok == n for n, ok in stats.values())


def history_pairs(repo, limit):
    log = subprocess.run(["git", "-C", repo, "log", "--raw", "--no-renames", "--format=", "-z", "--diff-filter=M"],
                         capture_output=True).stdout
    parts = log.split(b"\0")
    pairs, seen = [], set()
    i = 0
    while i + 1 < len(parts):
        meta, path = parts[i], parts[i + 1]
        i += 2
        meta = meta.strip().split()
        if len(meta) < 5:
            continue
        old, new = meta[2].decode(), meta[3].decode()
        if (old, new) in seen:
            continue
        seen.add((old, new))
        pairs.append((old, new, path.decode(errors="replace")))
    return pairs[:limit] if limit else pairs


def blob(repo, sha):
    return subprocess.run(["git", "-C", repo, "cat-file", "blob", sha], capture_output=True).stdout


def history_mode(args):
    pairs = history_pairs(args.repo, args.limit)
    tmp = tempfile.mkdtemp()
    fa, fb = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    stats = {alg: [0, 0] for alg in ALGS}
    lines = 0
    tg = tt = 0.0
    shown = 0
    for old, new, path in pairs:
        a, b = blob(args.repo, old), blob(args.repo, new)
        if b"\0" in a[:8000] or b"\0" in b[:8000]:
            continue
        open(fa, "wb").write(a)
        open(fb, "wb").write(b)
        lines += a.count(b"\n") + b.count(b"\n")
        for alg in ALGS:
            t0 = time.perf_counter()
            g = git_hunks(fa, fb, alg)
            t1 = time.perf_counter()
            m = tdiff_hunks(fa, fb, alg)
            t2 = time.perf_counter()
            tg += t1 - t0
            tt += t2 - t1
            stats[alg][0] += 1
            if g == m:
                stats[alg][1] += 1
            elif shown < args.show:
                shown += 1
                print(f"--- mismatch {path} {old[:8]}..{new[:8]} {alg}")
                print("git:\n" + g.decode(errors="replace")[:3000])
                print("tdiff:\n" + m.decode(errors="replace")[:3000])
    print(f"history of {args.repo}: {len(pairs)} file versions, {lines} lines")
    for alg, (n, ok) in stats.items():
        print(f"history {alg:9s}: {ok}/{n} identical")
    print(f"wall time incl. process start: git {tg:.1f} s, tdiff {tt:.1f} s")
    return all(ok == n for n, ok in stats.values())


def compare_pair(fa, fb, label, stats, timing, args, shown):
    for alg in ALGS:
        t0 = time.perf_counter()
        g = git_hunks(fa, fb, alg)
        t1 = time.perf_counter()
        m = tdiff_hunks(fa, fb, alg)
        t2 = time.perf_counter()
        timing[0] += t1 - t0
        timing[1] += t2 - t1
        stats[alg][0] += 1
        if g == m:
            stats[alg][1] += 1
        elif shown[0] < args.show:
            shown[0] += 1
            print(f"--- mismatch {label} {alg}")
            print("git:\n" + g.decode(errors="replace")[:3000])
            print("tdiff:\n" + m.decode(errors="replace")[:3000])


def trees_mode(args):
    old, new = args.old, args.new
    stats = {alg: [0, 0] for alg in ALGS}
    timing = [0.0, 0.0]
    shown = [0]
    files = lines = 0
    for root, _, names in os.walk(old):
        for name in sorted(names):
            fa = os.path.join(root, name)
            fb = os.path.join(new, os.path.relpath(fa, old))
            if not os.path.isfile(fb) or os.path.islink(fa):
                continue
            a, b = open(fa, "rb").read(), open(fb, "rb").read()
            if a == b or b"\0" in a[:8000] or b"\0" in b[:8000]:
                continue
            files += 1
            lines += a.count(b"\n") + b.count(b"\n")
            compare_pair(fa, fb, os.path.relpath(fa, old), stats, timing, args, shown)
    print(f"trees {os.path.basename(old.rstrip('/'))} -> {os.path.basename(new.rstrip('/'))}: "
          f"{files} changed files, {lines} lines")
    for alg, (n, ok) in stats.items():
        print(f"trees {alg:9s}: {ok}/{n} identical")
    print(f"wall time incl. process start: git {timing[0]:.1f} s, tdiff {timing[1]:.1f} s")
    return all(ok == n for n, ok in stats.values())


SPACE_MODES = [["-w"], ["-b"], ["--ignore-space-at-eol"]]


def respace(rng, line):
    out = []
    for ch in line:
        if ch == " " and rng.random() < 0.3:
            out.append(rng.choice(["", "  ", "\t", " \t"]))
        else:
            out.append(ch)
    s = "".join(out)
    if rng.random() < 0.2:
        s += rng.choice([" ", "\t", "  "])
    if rng.random() < 0.1:
        s = rng.choice([" ", "\t"]) + s
    return s


def space_mode(args):
    rng = random.Random(args.seed)
    tmp = tempfile.mkdtemp()
    fa, fb = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    stats = {(alg, m[0]): [0, 0] for alg in ALGS for m in SPACE_MODES}
    shown = 0
    for t in range(args.n):
        a = random_text(rng, rng.randint(0, args.max_lines))
        b = [respace(rng, l) for l in mutate(rng, a, rng.choice([0.0, 0.05, 0.2]))]
        open(fa, "w").write(join(a, rng))
        open(fb, "w").write(join(b, rng))
        for alg in ALGS:
            for mode in SPACE_MODES:
                g = git_hunks(fa, fb, alg, True, mode)
                m = tdiff_hunks(fa, fb, alg, True, mode)
                stats[(alg, mode[0])][0] += 1
                if g == m:
                    stats[(alg, mode[0])][1] += 1
                elif shown < args.show:
                    shown += 1
                    print(f"--- mismatch #{t} {alg} {mode[0]}")
                    print(repr(open(fa).read()), "=====", repr(open(fb).read()), sep="\n")
                    print("git:\n" + g.decode(errors="replace"))
                    print("tdiff:\n" + m.decode(errors="replace"))
    for (alg, mode), (n, ok) in stats.items():
        print(f"space {alg:9s} {mode:22s}: {ok}/{n} identical")
    return all(ok == n for n, ok in stats.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["random", "history", "trees", "space"])
    p.add_argument("old", nargs="?")
    p.add_argument("new", nargs="?")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--max-lines", type=int, default=40)
    p.add_argument("--seed", type=int, default=40)
    p.add_argument("--repo", default=os.path.join(HERE, "..", ".."))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--show", type=int, default=2)
    a = p.parse_args()
    ok = {"random": random_mode, "history": history_mode, "trees": trees_mode, "space": space_mode}[a.mode](a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
