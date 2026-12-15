#!/usr/bin/env bash
# Runs every example under all four collectors and checks each output
# against examples/expected/, which holds what Guile 3.0 prints for the same
# program. If guile is installed, it also reruns Guile to confirm the
# expected files are still what Guile prints.
#
#   oracle/run.sh            check outputs (128 MiB heap, the size mark-sweep
#                            needs for cache.scm)
#   oracle/run.sh --stress   also run cycles.scm with a collection every
#                            1000 allocations and the verifier on
set -u
cd "$(dirname "$0")/.."
make -s tgc || exit 1
fail=0
if command -v guile >/dev/null; then
    for f in examples/*.scm; do
        b=$(basename "$f" .scm)
        if guile --no-auto-compile -s "$f" 2>/dev/null | cmp -s - "examples/expected/$b.txt"; then
            echo "guile   $b: matches expected"
        else
            echo "guile   $b: DIFFERS from expected"; fail=1
        fi
    done
else
    echo "guile not installed; trusting examples/expected/"
fi
for f in examples/*.scm; do
    b=$(basename "$f" .scm)
    for k in marksweep copy compact gen; do
        if ./tgc run --gc "$k" --heap 128M "$f" 2>/dev/null | cmp -s - "examples/expected/$b.txt"; then
            printf '%-9s %s: same as guile\n' "$k" "$b"
        else
            printf '%-9s %s: DIFFERS\n' "$k" "$b"; fail=1
        fi
    done
done
if [ "${1:-}" = "--stress" ]; then
    for k in marksweep copy compact gen; do
        if ./tgc run --gc "$k" --heap 4M --stress 1000 --verify --poison examples/cycles.scm \
               2>/dev/null | cmp -s - examples/expected/cycles.txt; then
            printf '%-9s cycles under stress and verify: ok\n' "$k"
        else
            printf '%-9s cycles under stress and verify: FAILED\n' "$k"; fail=1
        fi
    done
fi
[ $fail = 0 ] && echo "oracle: all outputs match" || echo "oracle: MISMATCH"
exit $fail
