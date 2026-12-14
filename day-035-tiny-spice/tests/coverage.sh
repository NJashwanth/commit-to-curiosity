#!/usr/bin/env bash
# Line coverage of src/ from the test suite, using g++ --coverage and gcov's
# JSON output. Header-only code (linalg.hpp, templates) is compiled into
# several objects, so lines are merged across all of them before counting.
# The CLI's main.cpp is a three-line wrapper and is left out.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/cov
rm -rf "$out" && mkdir -p "$out"
flags="-std=c++20 -O0 -g --coverage -Isrc"
objs=()
for f in src/*.cpp tests/*.cpp; do
  [ "$f" = src/main.cpp ] && continue
  o="$out/$(basename "$(dirname "$f")")_$(basename "${f%.cpp}").o"
  g++ $flags -c "$f" -o "$o" &
  objs+=("$o")
done
wait
g++ $flags -o "$out/test_runner" "${objs[@]}"
"$out/test_runner"
(cd "$out" && gcov --json-format --stdout ./*.gcda 2>/dev/null) | python3 tests/covmerge.py
