"""Studies of tiny-zstd against libzstd (through python-zstandard).

    python3 scripts/study.py CORPUS decode   # libzstd frames -> tzstd
    python3 scripts/study.py CORPUS encode   # tzstd frames -> libzstd, sizes and speed
    python3 scripts/study.py CORPUS dict     # small files with a trained dictionary
    python3 scripts/study.py CORPUS damage   # differential fuzzing of damaged frames
"""
import glob, hashlib, os, random, subprocess, sys, tempfile, time
import zstandard as z

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "..", "target", "release", "tzstd")
corpus, what = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(corpus, "*")))
tmp = tempfile.mkdtemp()


def run(args):
    t = time.perf_counter()
    r = subprocess.run([T] + args, capture_output=True)
    return r, time.perf_counter() - t


def libzstd_params(level):
    if level == "22L":
        return z.ZstdCompressor(compression_params=z.ZstdCompressionParameters.from_level(
            22, window_log=27, enable_ldm=True, write_checksum=True))
    return z.ZstdCompressor(level=level, write_checksum=True)


def best_time(fn, reps=3):
    best = None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t
        best = dt if best is None or dt < best else best
    return out, best


def decode():
    print(f"libzstd {'.'.join(map(str, z.ZSTD_VERSION))} frames decoded by tzstd")
    print(f"{'file':<14} {'level':>5} {'frame':>10} {'same':>5} {'tzstd MB/s':>11} {'libzstd MB/s':>13}")
    total = same = 0
    sp = {}
    for f in files:
        data = open(f, "rb").read()
        mb = len(data) / 1e6
        for level in [-5, 1, 3, 6, 9, 12, 15, 19, "22L"]:
            c = libzstd_params(level).compress(data)
            p = os.path.join(tmp, "x.zst")
            open(p, "wb").write(c)
            times = []
            ok = True
            for _ in range(3):
                r, dt = run(["d", "-o", os.path.join(tmp, "x.out"), p])
                times.append(dt)
                ok = ok and r.returncode == 0 and open(os.path.join(tmp, "x.out"), "rb").read() == data
            d = z.ZstdDecompressor()
            _, lt = best_time(lambda: d.decompress(c, max_output_size=len(data) + 1))
            total += 1
            same += ok
            ours = mb / min(times)
            sp.setdefault(level, []).append((ours, mb / lt))
            print(f"{os.path.basename(f):<14} {str(level):>5} {len(c):>10} {'yes' if ok else 'NO':>5} {ours:>11.0f} {mb / lt:>13.0f}", flush=True)
    print(f"\n{same} of {total} frames decode byte for byte")
    print("median speed by level (tzstd / libzstd, MB/s):")
    for level, v in sp.items():
        o = sorted(x[0] for x in v)[len(v) // 2]
        l = sorted(x[1] for x in v)[len(v) // 2]
        print(f"  {str(level):>4}: {o:6.0f} / {l:6.0f}  ({o / l:.2f}x)")


def encode():
    levels = [int(x) for x in os.environ.get("LEVELS", "-5,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19").split(",")]
    print(f"tzstd frames read back by libzstd {'.'.join(map(str, z.ZSTD_VERSION))}; sizes against libzstd at the same level")
    print(f"{'file':<14} {'level':>5} {'tzstd':>10} {'libzstd':>10} {'ratio':>6} {'tzstd MB/s':>10} {'libzstd MB/s':>12} {'read':>5}")
    tot = {}
    ok_all = n = 0
    for f in files:
        data = open(f, "rb").read()
        mb = len(data) / 1e6
        for level in levels:
            p = os.path.join(tmp, "o.zst")
            arg = f"-{level}" if level > 0 else f"--fast={-level}"
            r, dt = run(["c", arg, "-o", p, f])
            c = open(p, "rb").read()
            try:
                ok = z.ZstdDecompressor().decompress(c, max_output_size=len(data) + 1) == data
            except Exception:
                ok = False
            cc = z.ZstdCompressor(level=level, write_checksum=True)
            ref, lt = best_time(lambda: cc.compress(data), reps=1 if level >= 16 else 3)
            n += 1
            ok_all += ok
            t = tot.setdefault(level, [0, 0, 0.0, 0.0, 0])
            t[0] += len(c)
            t[1] += len(ref)
            t[2] += dt
            t[3] += lt
            t[4] += len(data)
            print(f"{os.path.basename(f):<14} {level:>5} {len(c):>10} {len(ref):>10} {len(c) / len(ref):>6.3f} {mb / dt:>10.1f} {mb / lt:>12.1f} {'yes' if ok else 'NO':>5}", flush=True)
    print(f"\nlibzstd read {ok_all} of {n} tzstd frames back to the original")
    print("corpus totals:")
    print(f"{'level':>5} {'tzstd':>10} {'libzstd':>10} {'ratio':>6} {'tzstd MB/s':>10} {'libzstd MB/s':>12}")
    for level, (a, b, dt, lt, size) in tot.items():
        print(f"{level:>5} {a:>10} {b:>10} {a / b:>6.3f} {size / 1e6 / dt:>10.1f} {size / 1e6 / lt:>12.1f}")


def dictionary():
    pkgs = sorted(glob.glob("/usr/local/go/src/net/http/*.go") + glob.glob("/usr/local/go/src/net/*.go"))
    rng = random.Random(47)
    rng.shuffle(pkgs)
    samples = [open(p, "rb").read() for p in pkgs]
    samples = [s[:4000] for s in samples]
    train, test = samples[: len(samples) // 2], samples[len(samples) // 2 :]
    d = z.train_dictionary(16384, train)
    dp = os.path.join(tmp, "d.dict")
    open(dp, "wb").write(d.as_bytes())
    raw = sum(len(s) for s in test)
    print(f"{len(test)} Go files cut to 4000 bytes ({raw} bytes), dictionary of {len(d.as_bytes())} bytes trained by libzstd on {len(train)} others")
    print(f"{'level':>5} {'tzstd':>8} {'libzstd':>8} {'tzstd+dict':>10} {'libzstd+dict':>12} {'read':>5}")
    for level in [1, 3, 9, 19]:
        a = b = c = e = 0
        ok = True
        cc = z.ZstdCompressor(level=level, write_checksum=True)
        cd = z.ZstdCompressor(level=level, dict_data=d, write_checksum=True)
        dd = z.ZstdDecompressor(dict_data=d)
        for i, s in enumerate(test):
            p = os.path.join(tmp, "s")
            open(p, "wb").write(s)
            run(["c", f"-{level}", "-o", p + ".zst", p])
            x = open(p + ".zst", "rb").read()
            run(["c", f"-{level}", "-D", dp, "-o", p + ".dz", p])
            y = open(p + ".dz", "rb").read()
            ok = ok and z.ZstdDecompressor().decompress(x) == s and dd.decompress(y) == s
            a += len(x)
            c += len(y)
            b += len(cc.compress(s))
            e += len(cd.compress(s))
        print(f"{level:>5} {a:>8} {b:>8} {c:>10} {e:>12} {'yes' if ok else 'NO':>5}")


def damage():
    rng = random.Random(47)
    trials = int(os.environ.get("TRIALS", "4000"))
    sources = [(os.path.basename(f), open(f, "rb").read()[:300_000]) for f in files if "noise" not in f]
    counts = {}
    print(f"{trials} damaged frames per source; each decoded by tzstd and libzstd")
    for name, data in sources:
        for level in [1, 19]:
            good = z.ZstdCompressor(level=level, write_checksum=level == 19).compress(data)
            batch = []
            for k in range(trials):
                c = bytearray(good)
                while bytes(c) == good:
                    for _ in range(rng.randrange(1, 4)):
                        r = rng.random()
                        i = rng.randrange(len(c))
                        if r < 0.45:
                            c[i] ^= 1 << rng.randrange(8)
                        elif r < 0.9:
                            c[i] = rng.randrange(256)
                        else:
                            c = c[:i]
                p = os.path.join(tmp, f"dmg{k}.zst")
                open(p, "wb").write(c)
                batch.append((p, bytes(c)))
            ours = {}
            for i in range(0, len(batch), 500):
                part = batch[i : i + 500]
                r = subprocess.run([T, "test"] + [p for p, _ in part], capture_output=True, text=True)
                if "panicked" in r.stderr:
                    print("PANIC", r.stderr[-500:])
                    sys.exit(1)
                for line in r.stdout.splitlines():
                    p, _, rest = line.partition(": ")
                    ours[p] = rest.startswith("OK")
            key = f"{name} l{level}"
            c = counts.setdefault(key, {"both reject": 0, "both accept, same output": 0, "only tzstd rejects": 0, "only libzstd rejects": 0, "accept, outputs differ": 0})
            for p, frame in batch:
                try:
                    lout = z.ZstdDecompressor().decompress(frame, max_output_size=1 << 26)
                    lok = True
                except Exception:
                    lok = False
                if ours[p] and lok:
                    r = subprocess.run([T, "d", p], capture_output=True)
                    c["both accept, same output" if r.stdout == lout else "accept, outputs differ"] += 1
                elif ours[p]:
                    c["only libzstd rejects"] += 1
                elif lok:
                    c["only tzstd rejects"] += 1
                else:
                    c["both reject"] += 1
                os.remove(p)
            print(key, c, flush=True)
    agg = {}
    for c in counts.values():
        for k, v in c.items():
            agg[k] = agg.get(k, 0) + v
    print("\ntotal:", agg)


{"decode": decode, "encode": encode, "dict": dictionary, "damage": damage}[what]()
