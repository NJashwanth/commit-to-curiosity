#!/bin/sh
# Compiles every example to WebAssembly with clang's wasm32 target. The .wasm
# files are committed, so this is only needed after editing a .c file.
set -e
cd "$(dirname "$0")"
for src in *.c; do
    out="${src%.c}.wasm"
    clang --target=wasm32 -O2 -nostdlib -mbulk-memory -mnontrapping-fptoint \
        -Wl,--no-entry -Wl,--strip-debug -o "$out" "$src"
    echo "$out: $(wc -c < "$out") bytes"
done
