#!/usr/bin/env bash
# Walk through tiny-delaunay. Takes about a minute.
# Run from day-042-tiny-delaunay/; builds the release binary first.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
tdel() { ./target/release/tdel "$@"; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

step() { printf '\n== %s ==\n$ %s\n' "$1" "$2"; }

step "1. plain floats against exact arithmetic on one orientation test" "tdel orient-grid --size 256"
tdel orient-grid --size 256

step "2. how often each stage of the predicates is needed" "tdel stages"
tdel stages

step "3. triangulate a million points and prove the result is Delaunay" \
     "tdel gen uniform 1000000 --out pts.bin && tdel tri pts.bin --check"
tdel gen uniform 1000000 --out "$work/pts.bin"
tdel tri "$work/pts.bin" --check
tdel tri "$work/pts.bin" --algo dc --check

step "4. degenerate input: an integer lattice has a tie in every square" \
     "tdel gen grid 10000 --out grid.txt && tdel tri grid.txt --check"
tdel gen grid 10000 --out "$work/grid.txt"
tdel tri "$work/grid.txt" --check

step "5. the same code with plain floats, on hostile and harmless inputs" "tdel robust --n 2000 --runs 10"
tdel robust --n 2000 --runs 10

step "6. one failure up close: 2,000 points on a circle" \
     "tdel gen circle 2000 --out c.txt && tdel tri c.txt --naive --check"
tdel gen circle 2000 --out "$work/c.txt"
tdel tri "$work/c.txt" --naive --check
tdel tri "$work/c.txt" --algo dc --naive --check || true
tdel tri "$work/c.txt" --check

step "7. a Voronoi diagram" "tdel gen normal 200 --out n.txt && tdel tri n.txt --svg docs/voronoi.svg --voronoi"
tdel gen normal 200 --seed 4 --out "$work/n.txt"
tdel tri "$work/n.txt" --svg docs/voronoi.svg --voronoi

step "8. speed of both algorithms and every insertion order" "tdel bench --n 1000000"
tdel bench --n 1000000
