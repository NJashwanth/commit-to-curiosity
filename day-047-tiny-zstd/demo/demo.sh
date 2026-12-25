#!/usr/bin/env bash
# tiny-zstd walkthrough. Needs the corpus (scripts/make_corpus.sh corpus) and
# python-zstandard for the libzstd side (PY=path/to/python with `zstandard`).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
C=${CORPUS:-corpus}
T=./target/release/tzstd
W=$(mktemp -d)
cargo build --release -q

echo "== 1. tzstd compresses Go's net sources at level 19, libzstd reads it back"
$T c -19 -v -o $W/net.tz19 $C/go-net.tar
$PY - "$C/go-net.tar" "$W/net.tz19" <<'PY'
import hashlib, sys, zstandard as z
data = open(sys.argv[1], "rb").read()
ours = open(sys.argv[2], "rb").read()
back = z.ZstdDecompressor().decompress(ours)
ref = z.ZstdCompressor(level=19, write_checksum=True).compress(data)
print(f"input   {len(data):>9} bytes  sha256 {hashlib.sha256(data).hexdigest()[:16]}")
print(f"libzstd decodes tzstd's {len(ours)} bytes to sha256 {hashlib.sha256(back).hexdigest()[:16]}")
print(f"libzstd {'.'.join(map(str, z.ZSTD_VERSION))} level 19 makes {len(ref)} bytes; tzstd is {len(ours) / len(ref):.4f}x that")
open(sys.argv[2] + ".ref", "wb").write(ref)
PY

echo
echo "== 2. and the other way: tzstd decodes libzstd's frame"
$T d -o $W/net.back $W/net.tz19.ref
sha256sum $C/go-net.tar $W/net.back | awk '{n=split($2,a,"/"); print substr($1,1,16), a[n]}'

echo
echo "== 3. what is inside the frame (the first 3 of its blocks)"
$T explain --blocks 3 $W/net.tz19

echo
echo "== 4. levels 1 to 19 on the same file (sizes, speed, round trip checked)"
$T bench -L 1-19 $C/go-net.tar

echo
echo "== 5. a dictionary for small files"
$PY - "$W" <<'PY'
import glob, sys, zstandard as z
files = sorted(glob.glob("/usr/local/go/src/net/http/*.go"))
samples = [open(f, "rb").read()[:4000] for f in files]
d = z.train_dictionary(16384, samples[::2])
open(sys.argv[1] + "/http.dict", "wb").write(d.as_bytes())
open(sys.argv[1] + "/small.go", "wb").write(samples[1])
print(f"dictionary of {len(d.as_bytes())} bytes trained by libzstd on {len(samples[::2])} files; test file {files[1].split('/')[-1]}, {len(samples[1])} bytes")
PY
$T c -19 -o $W/small.plain $W/small.go
$T c -19 -D $W/http.dict -o $W/small.dict $W/small.go
echo "level 19 without a dictionary: $(stat -c %s $W/small.plain) bytes; with it: $(stat -c %s $W/small.dict) bytes"
$T d -D $W/http.dict $W/small.dict | cmp - $W/small.go && echo "round trip with the dictionary: identical"
$T d $W/small.dict > /dev/null 2>&1 || echo "without it: $($T d $W/small.dict 2>&1 >/dev/null)"

echo
echo "== 6. damage: one flipped bit in the middle of a checksummed frame"
cp $W/net.tz19 $W/bad.zst
$PY -c "import sys; p=sys.argv[1]; b=bytearray(open(p,'rb').read()); b[len(b)//2]^=4; open(p,'wb').write(b)" $W/bad.zst
$T test $W/bad.zst | sed "s|$W/||" || true
rm -rf "$W"
