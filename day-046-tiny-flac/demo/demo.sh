#!/usr/bin/env bash
# tiny-flac demo: encode the same music with flac 1.4.3 and tflac and compare
# byte for byte, look inside the frames, decode back, survive damage, and see
# what variable block sizes save. Needs flac, ffmpeg, fluidsynth,
# fluid-soundfont-gm and espeak-ng for the corpus (apt install ...).
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
T=target/release/tflac
[ -f corpus/piano-44k-16.wav ] || python3 scripts/make_corpus.py corpus > /dev/null
out=$(mktemp -d)

echo "== flac and tflac, same input, same settings, every level"
for lvl in 0 2 5 8; do
  flac -s -f --no-seektable --no-padding -$lvl corpus/piano-44k-16.wav -o $out/ref.flac 2>/dev/null
  $T encode corpus/piano-44k-16.wav -$lvl --libflac-vendor -o $out/ours.flac 2>/dev/null
  printf -- "-%s: %s bytes, " $lvl "$(stat -c%s $out/ref.flac)"
  cmp -s $out/ref.flac $out/ours.flac && echo "identical" || echo "DIFFERENT"
done
sha256sum $out/ref.flac $out/ours.flac | sed "s|$out/||"

echo
echo "== what flac -8 chose for the first two frames"
$T explain $out/ours.flac --frames 2

echo
echo "== decode back and test"
$T decode $out/ours.flac -o $out/back.wav
$T test $out/ours.flac | sed "s|$out/||"
python3 - "$out/back.wav" corpus/piano-44k-16.wav <<'PY'
import sys
pcm = lambda p: (lambda b: b[b.find(b"data") + 8:])(open(p, "rb").read())
print("decoded PCM equals the input:", pcm(sys.argv[1]) == pcm(sys.argv[2]))
PY

echo
echo "== flip 5 bits, then decode through the damage"
python3 - "$out/ours.flac" "$out/bad.flac" <<'PY'
import random, sys
b = bytearray(open(sys.argv[1], "rb").read())
r = random.Random(46)
for _ in range(5):
    b[r.randrange(10000, len(b))] ^= 1 << r.randrange(8)
open(sys.argv[2], "wb").write(b)
PY
$T test $out/bad.flac | sed "s|$out/||" || true
$T decode --resilient $out/bad.flac -o $out/bad.wav 2>&1 | sed "s|$out/||"
flac -s -f -d -F $out/bad.flac -o $out/bad-flac.wav 2>/dev/null || true
python3 - "$out/bad.wav" "$out/bad-flac.wav" <<'PY'
import sys
pcm = lambda p: (lambda b: b[b.find(b"data") + 8:])(open(p, "rb").read())
print("tflac's repaired PCM equals flac -F's:", pcm(sys.argv[1]) == pcm(sys.argv[2]))
PY

echo
echo "== variable block sizes against flac -8 on the band track"
flac -s -f --no-seektable --no-padding -8 corpus/band-44k-16.wav -o $out/f8.flac 2>/dev/null
$T encode corpus/band-44k-16.wav -8 --varblock -o $out/vb.flac 2>/dev/null
$T encode corpus/band-44k-16.wav -8 --escapes --varblock -o $out/vbx.flac 2>/dev/null
for f in f8 vb vbx; do
  flac -s -t $out/$f.flac && ok="flac -t ok" || ok="flac REJECTS"
  printf "%-4s %9s bytes  %s\n" $f "$(stat -c%s $out/$f.flac)" "$ok"
done
$T explain $out/vb.flac --frames 0 | sed -n 1p
python3 - "$out/vb.flac" <<'PY'
import collections, subprocess, sys
out = subprocess.run(["target/release/tflac", "explain", sys.argv[1], "--frames", "100000"], capture_output=True, text=True).stdout
sizes = collections.Counter(int(l.split()[3]) for l in out.splitlines() if l.startswith("frame "))
print("block sizes used:", ", ".join(f"{k} x{v}" for k, v in sorted(sizes.items())))
PY
rm -rf "$out"
