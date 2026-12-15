#!/usr/bin/env bash
# Smoke tests for the tgc command line. Run by `make check`.
set -u
cd "$(dirname "$0")/.."
make -s tgc || exit 1
fail=0
expect() {   # expect NAME WANT COMMAND...
    local name=$1 want=$2; shift 2
    local got; got=$("$@" 2>&1)
    if printf '%s' "$got" | grep -qF -- "$want"; then echo "ok   $name"
    else echo "FAIL $name: wanted '$want', got:"; printf '%s\n' "$got" | head -5; fail=1; fi
}
expect "run -e" "(1 4 9)" ./tgc run -e "(display (map (lambda (x) (* x x)) '(1 2 3)))"
for k in ms copy compact gen; do
    expect "run --gc $k" "500500" ./tgc run --gc $k --heap 1M -e "(display (apply + (iota 1000 1)))"
done
expect "stdin" "42" sh -c 'echo "(display 42)" | ./tgc run -'
expect "error exit" "error:" ./tgc run -e "(car 5)"
expect "stats" "collections" ./tgc run --stats --heap 256K -e "(define (f n) (if (= n 0) 0 (begin (make-vector 100 0) (f (- n 1))))) (f 3000)"
expect "compare" "all four collectors printed the same output" ./tgc compare --heap 1M examples/cycles.scm
expect "census" "pair" ./tgc census -e "(define keep (iota 1000))"
expect "minheap" "gen" ./tgc minheap -e "(define keep (iota 20000))"
expect "bugs" "verifier" ./tgc bugs --heap 2M examples/cycles.scm
expect "fragmentation message" "largest hole" ./tgc run --gc ms --heap 4M -e "(define l (iota 60000)) (gc) (define v (list->vector l))"
expect "bad option" "usage" ./tgc run --gc nope -e 1
expect "bad command" "unknown command" ./tgc frobnicate -e 1
[ $fail = 0 ] && echo "cli: all passed" || echo "cli: FAILED"
exit $fail
