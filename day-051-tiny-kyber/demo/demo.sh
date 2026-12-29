#!/usr/bin/env bash
# Round trip at every level, the full NIST ACVP run and the benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
bin=target/release/tiny-kyber
work=$(mktemp -d)
for level in 512 768 1024; do
  echo "== ML-KEM-$level =="
  $bin keygen --level "$level" --out "$work/alice"
  $bin encaps --pk "$work/alice.pk" --out "$work/ct.bin"
  $bin decaps --sk "$work/alice.sk" --ct "$work/ct.bin"
  echo
done
echo "== NIST ACVP vectors =="
$bin kat --dir vectors
echo
echo "== bench (2000 iterations per operation) =="
$bin bench --iters 2000
rm -rf "$work"
