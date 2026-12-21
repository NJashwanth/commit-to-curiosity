#!/usr/bin/env bash
# Walk through tiny-bzip2. Needs Go and the real bzip2 on PATH.
# Usage: demo/demo.sh   (from the project folder; output also in demo/output.txt)
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
go build -o "$work/tbz" ./cmd/tbz
tbz="$work/tbz"
goroot=$(go env GOROOT)

say() { printf '\n== %s\n' "$*"; }

say "1. Compress a Go source file and compare with bzip2 -9, byte for byte"
cp "$goroot/src/net/http/server.go" "$work/server.go"
"$tbz" c -9 "$work/server.go"
bzip2 -c -9 "$work/server.go" > "$work/ref.bz2"
ls -l "$work/server.go" "$work/server.go.bz2" | awk '{print $5, $NF}' | sed "s|$work/||"
cmp "$work/server.go.bz2" "$work/ref.bz2" && echo "identical to bzip2 -9 ($(sha256sum < "$work/ref.bz2" | cut -c1-16)...)"
"$tbz" d -o "$work/back.go" "$work/server.go.bz2" && cmp "$work/back.go" "$work/server.go" && echo "decodes back exactly"

say "2. Inside the file: one block, split into its sections"
"$tbz" explain "$work/server.go.bz2" | sed "s|$work/||"

say "3. What each stage buys (bits per input byte)"
"$tbz" stages "$work/server.go" | sed "s|$work/||"

say "4. A periodic block: aaaabbbb x 3000 has 3000 equal copies of each rotation"
python3 -c "import sys; sys.stdout.write('aaaabbbb'*3000)" > "$work/periodic"
"$tbz" c -o "$work/periodic.bz2" "$work/periodic"
bzip2 -c -9 "$work/periodic" > "$work/periodic.ref.bz2"
cmp "$work/periodic.bz2" "$work/periodic.ref.bz2" && echo "identical to bzip2 -9; origPtr:"
"$tbz" explain "$work/periodic.ref.bz2" | awk 'NR==3 {print "  bzip2 puts rotation 0 at row", $10, "of", $5, "(an order of equal rotations that only its fallbackSort gives)"}'

say "5. A randomised block (bzip2 0.9.0 style), still read by today's bzip2"
"$tbz" c -random -o "$work/rnd.bz2" "$work/server.go"
"$tbz" explain "$work/rnd.bz2" | tail -1 | awk '{print "  block flagged:", $NF}'
bzip2 -d -c "$work/rnd.bz2" | cmp - "$work/server.go" && echo "  bzip2 -d undoes the flips: output matches"

say "6. Damage one block of a multi-block file and recover the others"
cat "$goroot"/src/net/http/*.go > "$work/http.txt"
truncate -s 1000000 "$work/http.txt"
"$tbz" c -1 "$work/http.txt"
python3 - "$work/http.txt.bz2" <<'PY'
import sys
p = sys.argv[1]
b = bytearray(open(p, 'rb').read())
b[len(b) // 2] ^= 0xFF
open(p, 'wb').write(b)
PY
bzip2 -t "$work/http.txt.bz2" 2>&1 | head -1 | sed "s|$work/||" || true
"$tbz" recover -o "$work/salvaged" "$work/http.txt.bz2"
cmp -s <(head -c 300000 "$work/http.txt") <(head -c 300000 "$work/salvaged") && echo "the first blocks match the original"

say "7. Parallel blocks give the same bytes"
cat "$goroot"/src/*/*.go "$goroot"/src/*/*/*.go > "$work/src8.txt"
truncate -s 8000000 "$work/src8.txt"
for j in 1 4; do
  TIMEFORMAT="  -j $j: %R s"
  time "$tbz" c -1 -j $j -o "$work/p$j.bz2" "$work/src8.txt"
done
TIMEFORMAT="  bzip2 -1: %R s"
time bzip2 -c -1 "$work/src8.txt" > /dev/null
cmp "$work/p1.bz2" "$work/p4.bz2" && bzip2 -c -1 "$work/src8.txt" | cmp - "$work/p4.bz2" && echo "  -j 1, -j 4 and bzip2 -1 are identical"

say "8. Oracle over a whole directory"
"$tbz" oracle -levels 1,9 "$goroot/src/encoding"
