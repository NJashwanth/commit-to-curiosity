#!/usr/bin/env bash
# A tour of tiny-fluid in about five minutes on four cores. Output goes to
# demo/output.txt; pictures to demo/.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
T=./target/release/tfl
run() { echo; echo "\$ tfl $*"; $T "$@"; }
{
  echo "tiny-fluid demo, $(date -u +%Y-%m-%d)"
  run poisson --n 64,128,256
  run tgv --n 16,32,64,128
  run cavity --re 100 --n 64 --png demo/cavity_re100.png --svg demo/cavity_re100.svg
  run ghia --n 64 --re 400,1000
  run lbm-cavity --re 100 --n 64
  run cylinder --case 2d1 --d 20
  run cylinder --case 2d2 --d 20 --t-end 12 --png demo/vortex_street.png --svg demo/cylinder_forces.svg --frames demo/frames --every 100 --frames-from 11
} 2>&1 | tee demo/output.txt
if command -v ffmpeg > /dev/null; then
  ffmpeg -loglevel error -y -framerate 12 -i demo/frames/frame%05d.png \
    -vf "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse" demo/vortex_street.gif
  echo "wrote demo/vortex_street.gif" | tee -a demo/output.txt
fi
rm -rf demo/frames
