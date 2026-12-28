#!/usr/bin/env bash
# Build tiny-font, render the sample line, a glyph and a glyph sheet, and
# compare against FreeType at three sizes. Output goes to demo/.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
bin=target/release/tiny-font
font=fonts/DejaVuSans.ttf
{
  echo "$ tiny-font info $font"
  $bin info $font
  echo
  echo "$ tiny-font glyph $font g --size 64 --out demo/g.pgm"
  $bin glyph $font g --size 64 --out demo/g.pgm
  $bin glyph $font g --size 64 --out demo/g.png > /dev/null
  echo
  echo "$ tiny-font glyph $font 8 --size 14"
  $bin glyph $font 8 --size 14
  echo
  echo "$ tiny-font render $font \"Hello, curiosity!\" --size 32 --out demo/hello.png"
  $bin render $font "Hello, curiosity!" --size 32 --out demo/hello.png
  echo
  echo "$ tiny-font render $font \"AVATAR WAVE Type\" --size 40 --out demo/kerned.png"
  $bin render $font "AVATAR WAVE Type" --size 40 --out demo/kerned.png
  echo "$ tiny-font render $font \"AVATAR WAVE Type\" --size 40 --no-kern --out demo/unkerned.png"
  $bin render $font "AVATAR WAVE Type" --size 40 --no-kern --out demo/unkerned.png
  echo
  echo "$ tiny-font sheet $font --size 24 --out demo/sheet.png"
  $bin sheet $font --size 24 --out demo/sheet.png
  for size in 12 24 48; do
    echo
    echo "$ tiny-font compare $font --size $size"
    $bin compare $font --size $size
  done
  echo
  echo "$ tiny-font compare $font --size 24 --glyphs  (worst 8 by exact max)"
  $bin compare $font --size 24 --glyphs | head -108 | tail -107 | sort -k3 -n -r | head -8
} 2>&1 | tee demo/output.txt
