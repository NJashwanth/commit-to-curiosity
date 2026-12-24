#!/usr/bin/env python3
"""Hold tflac against flac 1.4.3 on every corpus file at every level.

For each file and level: encode with flac and with tflac (same metadata:
no seek table, no padding, flac's vendor string), compare the files byte for
byte and frame by frame, check that flac accepts tflac's file, and that
tflac decodes flac's file to the same samples flac does.

usage: compare.py CORPUS_DIR [LEVELS] [extra tflac/flac flags...]
"""
import concurrent.futures as cf
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TFLAC = os.path.join(HERE, "..", "target", "release", "tflac")
corpus = sys.argv[1]
levels = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(9))
extra = sys.argv[3:]
files = sorted(f for f in os.listdir(corpus) if f.endswith(".wav"))
tmp = tempfile.mkdtemp()


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def one(job):
    name, level = job
    src = os.path.join(corpus, name)
    base = os.path.join(tmp, f"{name}.{level}")
    ref, ours = base + ".ref.flac", base + ".tf.flac"
    sh("flac", "-s", "-f", "--no-seektable", "--no-padding", f"-{level}", *extra, src, "-o", ref)
    r = sh(TFLAC, "encode", src, f"-{level}", *extra, "--libflac-vendor", "-o", ours)
    if r.returncode:
        return name, level, "tflac encode failed: " + r.stderr.strip(), 0, 0, 0, 0
    a, b = open(ref, "rb").read(), open(ours, "rb").read()
    d = sh(TFLAC, "diff", ref, ours).stdout
    frames = next((l for l in d.splitlines() if "frames identical" in l), "")
    if frames:
        same, total = int(frames.split()[0]), int(frames.split()[2])
    else:
        total = int(sh(TFLAC, "test", ref).stdout.split(", ")[1].split()[0])
        same = total
    t = sh("flac", "-s", "-t", ours)
    ok_flac = t.returncode == 0
    # tflac decoding flac's file must give the same WAV samples flac gives.
    sh("flac", "-s", "-f", "-d", ref, "-o", base + ".ref.wav")
    sh(TFLAC, "decode", ref, "-o", base + ".tf.wav")
    dec_ok = sh(TFLAC, "diff", ref, ref).returncode == 0 and samples_equal(base + ".ref.wav", base + ".tf.wav")
    for p in (ref, ours, base + ".ref.wav", base + ".tf.wav"):
        os.path.exists(p) and os.remove(p)
    status = "identical" if a == b else f"{same}/{total} frames"
    if not ok_flac:
        status += " FLAC-REJECTS"
    if not dec_ok:
        status += " DECODE-MISMATCH"
    return name, level, status, len(a), len(b), same, total


def samples_equal(p, q):
    # Compare the data chunks (headers can differ in harmless ways).
    def data(path):
        b = open(path, "rb").read()
        i = b.find(b"data")
        return b[i + 8:]
    return data(p) == data(q)


jobs = [(f, l) for f in files for l in levels]
results = {}
with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
    for r in ex.map(one, jobs):
        results[(r[0], r[1])] = r
ident = sum(1 for r in results.values() if r[2] == "identical")
fr_same = sum(r[5] for r in results.values())
fr_total = sum(r[6] for r in results.values())
w = max(len(f) for f in files)
print(f"{'file':<{w}}  " + "  ".join(f"-{l}".rjust(6) for l in levels))
for f in files:
    cells = []
    for l in levels:
        s = results[(f, l)][2]
        cells.append(("same" if s == "identical" else "DIFF").rjust(6))
    print(f"{f:<{w}}  " + "  ".join(cells))
print(f"\n{ident} of {len(jobs)} files byte for byte identical to flac; {fr_same} of {fr_total} frames identical")
bad = [r for r in results.values() if r[2] != "identical"]
for r in bad:
    print(f"  {r[0]} -{r[1]}: {r[2]} (flac {r[3]} bytes, tflac {r[4]} bytes)")
sys.exit(0 if not any("REJECTS" in r[2] or "MISMATCH" in r[2] for r in results.values()) else 1)
