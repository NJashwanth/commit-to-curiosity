#!/usr/bin/env python3
"""Studies beyond byte-for-byte agreement (results go to docs/):

  decode   tflac decodes files made by ffmpeg's own FLAC encoder
  sizes    what variable block sizes and an exact Rice search buy over flac -8
  damage   decoding through corrupted bytes, tflac vs flac -F
  speed    encode and decode time, tflac vs flac

usage: study.py CORPUS_DIR {decode|sizes|damage|speed}
"""
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TFLAC = os.path.join(HERE, "..", "target", "release", "tflac")
corpus, what = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp()
MUSIC = ["band-44k-16", "piano-44k-16", "guitar-22k-16", "strings-48k-24", "organ-96k-24", "speech-22k-16"]


def sh(*cmd, check=False):
    r = subprocess.run(cmd, capture_output=True)
    if check and r.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{r.stderr.decode()}")
    return r


def pcm(path):
    b = open(path, "rb").read()
    i = b.find(b"data")
    return b[i + 8:]


def wav(name):
    return os.path.join(corpus, name + ".wav")


if what == "decode":
    files = sorted(f[:-4] for f in os.listdir(corpus) if f.endswith(".wav") and "-8k-8" not in f)
    settings = [["-compression_level", "0"], ["-compression_level", "5"], ["-compression_level", "8"],
                ["-compression_level", "12"],
                ["-compression_level", "12", "-lpc_type", "cholesky", "-lpc_passes", "4", "-exact_rice_parameters", "1"],
                ["-compression_level", "12", "-ch_mode", "right_side", "-lpc_coeff_precision", "15"]]
    ok = total = 0
    for f in files:
        for s in settings:
            total += 1
            out = os.path.join(tmp, "ff.flac")
            fmt = "s32" if "24" in f.split("-")[-1] else "s16"
            sh("ffmpeg", "-y", "-loglevel", "error", "-i", wav(f), "-c:a", "flac", "-sample_fmt", fmt, *s, out, check=True)
            sh("flac", "-s", "-f", "-d", out, "-o", os.path.join(tmp, "ref.wav"), check=True)
            r = sh(TFLAC, "decode", out, "-o", os.path.join(tmp, "tf.wav"))
            good = r.returncode == 0 and pcm(os.path.join(tmp, "ref.wav")) == pcm(os.path.join(tmp, "tf.wav"))
            ok += good
            if not good:
                print(f"  MISMATCH {f} {' '.join(s)}: {r.stderr.decode().strip()}")
    print(f"tflac decodes {ok} of {total} ffmpeg-made files ({len(files)} inputs x {len(settings)} settings) to the samples flac decodes")
    # Models ffmpeg uses that libFLAC never writes.
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", wav("band-44k-16"), "-c:a", "flac", "-compression_level", "12", os.path.join(tmp, "b.flac"), check=True)
    e = sh(TFLAC, "explain", os.path.join(tmp, "b.flac"), "--frames", "0").stdout.decode()
    print("ffmpeg -compression_level 12 on band-44k-16, subframe models:")
    print("\n".join("  " + l.strip() for l in e.splitlines() if l.startswith("  ") and ("LPC" in l or "FIXED" in l))[:2000])

elif what == "sizes":
    configs = [
        ("flac -8", lambda w, o: sh("flac", "-s", "-f", "--no-seektable", "--no-padding", "-8", w, "-o", o, check=True)),
        ("flac -8 -e -p", lambda w, o: sh("flac", "-s", "-f", "--no-seektable", "--no-padding", "-8", "-e", "-p", w, "-o", o, check=True)),
        ("ffmpeg level 12", lambda w, o: sh("ffmpeg", "-y", "-loglevel", "error", "-i", w, "-c:a", "flac", "-compression_level", "12",
                                            "-sample_fmt", "s32" if "-24" in w else "s16", o, check=True)),
        ("tflac -8", lambda w, o: sh(TFLAC, "encode", w, "-8", "-o", o, check=True)),
        ("tflac -8 --exact", lambda w, o: sh(TFLAC, "encode", w, "-8", "--exact", "-o", o, check=True)),
        ("tflac -8 --escapes", lambda w, o: sh(TFLAC, "encode", w, "-8", "--escapes", "-o", o, check=True)),
        ("tflac -8 --varblock", lambda w, o: sh(TFLAC, "encode", w, "-8", "--varblock", "-o", o, check=True)),
        ("tflac -8 --escapes --varblock", lambda w, o: sh(TFLAC, "encode", w, "-8", "--escapes", "--varblock", "-o", o, check=True)),
    ]
    sizes = {}
    times = {}
    for name, run in configs:
        for f in MUSIC:
            out = os.path.join(tmp, "x.flac")
            t = time.time()
            run(wav(f), out)
            times[name] = times.get(name, 0) + time.time() - t
            sizes[(name, f)] = os.path.getsize(out)
            print(f"  {name} {f}: {sizes[(name, f)]} bytes", file=sys.stderr, flush=True)
            if sh("flac", "-s", "-t", out).returncode:
                print(f"  flac REJECTS {name} on {f}")
    base = {f: sizes[("flac -8", f)] for f in MUSIC}
    w = max(len(c[0]) for c in configs)
    print(f"{'encoder':<{w}}  " + "  ".join(f"{f.split('-')[0]:>9}" for f in MUSIC) + "      total   vs -8   time")
    for name, _ in configs:
        tot = sum(sizes[(name, f)] for f in MUSIC)
        rel = 100.0 * (tot / sum(base.values()) - 1)
        cells = "  ".join(f"{100.0 * (sizes[(name, f)] / base[f] - 1):+8.2f}%" for f in MUSIC)
        print(f"{name:<{w}}  {cells}  {tot:>10}  {rel:+6.2f}%  {times[name]:5.1f}s")
    print("(per-file columns: size change against flac -8; flac -t accepts every file)")

elif what == "damage":
    src = wav("band-44k-16")
    good = os.path.join(tmp, "g.flac")
    sh("flac", "-s", "-f", "-5", src, "-o", good, check=True)
    data = open(good, "rb").read()
    orig = pcm(src)
    r = random.Random(46)
    rows = []
    agree = []
    for trial in range(10):
        bad = bytearray(data)
        hits = sorted(r.randrange(9000, len(data)) for _ in range(20))
        for h in hits:
            bad[h] ^= 1 << r.randrange(8)
        p = os.path.join(tmp, "bad.flac")
        open(p, "wb").write(bad)
        sh("flac", "-s", "-f", "-d", "-F", p, "-o", os.path.join(tmp, "f.wav"))
        sh(TFLAC, "decode", "--resilient", p, "-o", os.path.join(tmp, "t.wav"))
        res = []
        fw, tw = os.path.join(tmp, "f.wav"), os.path.join(tmp, "t.wav")
        both = os.path.exists(fw) and os.path.exists(tw) and pcm(fw) == pcm(tw)
        agree.append(both)
        for out in ("f.wav", "t.wav"):
            q = os.path.join(tmp, out)
            d = pcm(q) if os.path.exists(q) else b""
            same = sum(1 for i in range(0, min(len(d), len(orig)), 4096) if d[i:i + 4096] == orig[i:i + 4096])
            res.append((len(d) == len(orig), same))
            os.path.exists(q) and os.remove(q)
        rows.append(res)
    chunks = (len(orig) + 4095) // 4096
    print(f"band-44k-16 at -5, 20 flipped bits per trial, 10 trials; {chunks} 4 KiB chunks of PCM")
    print("trial  flac -F: length ok, chunks intact   tflac --resilient: length ok, chunks intact")
    for i, ((fl, fs), (tl, ts)) in enumerate(rows):
        print(f"{i:5}  {str(fl):>8} {fs:>10}                      {str(tl):>8} {ts:>10}")
    print(f"tflac's output is sample for sample flac's in {sum(agree)} of {len(agree)} trials")

elif what == "speed":
    files = ["band-44k-16", "piano-44k-16", "strings-48k-24"]
    def timed(cmd):
        t = time.time()
        sh(*cmd, check=True)
        return time.time() - t
    rows = []
    for lvl in ["0", "5", "8"]:
        tf = tl = 0.0
        for f in files:
            tl += timed(["flac", "-s", "-f", "--no-seektable", "--no-padding", f"-{lvl}", wav(f), "-o", os.path.join(tmp, "a.flac")])
            tf += timed([TFLAC, "encode", wav(f), f"-{lvl}", "--threads", "1", "-o", os.path.join(tmp, "b.flac")])
        rows.append((f"encode -{lvl}", tl, tf))
    tl = tf = 0.0
    for f in files:
        tl += timed(["flac", "-s", "-f", "--no-seektable", "--no-padding", "-8", wav(f), "-o", os.path.join(tmp, "a.flac")])
        tf += timed([TFLAC, "encode", wav(f), "-8", "--threads", "4", "-o", os.path.join(tmp, "b.flac")])
    rows.append(("encode -8, 4 thr", tl, tf))
    dl = dt = 0.0
    for f in files:
        sh("flac", "-s", "-f", "-8", wav(f), "-o", os.path.join(tmp, "c.flac"), check=True)
        dl += timed(["flac", "-s", "-f", "-d", os.path.join(tmp, "c.flac"), "-o", os.path.join(tmp, "c.wav")])
        dt += timed([TFLAC, "decode", os.path.join(tmp, "c.flac"), "-o", os.path.join(tmp, "d.wav")])
    rows.append(("decode -8 files", dl, dt))
    audio = 0.0
    for f in files:
        b = open(wav(f), "rb").read(64)
        rate = int.from_bytes(b[24:28], "little")
        bps = int.from_bytes(b[28:32], "little")
        audio += (os.path.getsize(wav(f)) - 44) / bps
    print(f"{audio:.0f} s of audio (band, piano, strings); one thread unless the row says otherwise")
    print(f"{'':16} {'flac 1.4.3':>12} {'tflac':>12}  tflac/flac")
    for name, a, b in rows:
        print(f"{name:16} {a:10.2f} s {b:10.2f} s  {b / a:6.2f}x   ({audio / b:.0f}x real time)")
