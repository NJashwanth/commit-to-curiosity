#!/usr/bin/env bash
# Line coverage of src/ from the test suite, using gcc --coverage and gcov.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/cov
rm -rf "$out" && mkdir -p "$out"
flags="-std=gnu11 -O0 -g --coverage -ffp-contract=off -fno-strict-aliasing"
objs=()
for f in src/*.c; do
  [ "$f" = src/main.c ] && continue
  o="$out/$(basename "${f%.c}").o"
  gcc $flags -c "$f" -o "$o"
  objs+=("$o")
done
gcc $flags -o "$out/test_runner" "${objs[@]}" tests/*.c -lm
"$out/test_runner" >/dev/null
for f in src/*.c; do
  [ "$f" = src/main.c ] && continue
  gcov -n -o "$out" "$f" 2>/dev/null
done | awk '
  /^File /  { file = $2; gsub(/\047/, "", file) }
  /^Lines executed:/ {
    if (file ~ /^\/usr/ || seen[file]++) next
    split($2, a, "%"); pct = substr(a[1], 10) + 0; n = $4 + 0
    hit = pct * n / 100; th += hit; tn += n
    printf "  %-24s %6.1f%% of %5d lines\n", file, pct, n
  }
  END { printf "  %-24s %6.1f%% of %5d lines\n", "TOTAL", 100 * th / tn, tn }'
