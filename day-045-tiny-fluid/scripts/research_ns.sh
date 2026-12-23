#!/usr/bin/env bash
# The Navier-Stokes studies behind docs/: Ghia comparison, grid study at Re 1000,
# the donor-cell ablation, the Poisson benchmark and the Taylor-Green convergence.
set -euo pipefail
cd "$(dirname "$0")/.."
T=./target/release/tfl
mkdir -p docs
$T poisson --n 64,128,256,512 > docs/poisson.txt
$T tgv --n 16,32,64,128,256 > docs/tgv.txt
$T ghia --n 128 --re 100,400,1000 --svg docs/cavity_centrelines.svg > docs/ghia.txt
{
  for n in 32 64 128 256; do $T cavity --re 1000 --n $n; echo; done
} > docs/cavity_re1000_grids.txt
$T cavity --re 1000 --n 128 --png docs/cavity_re1000.png > /dev/null
{
  for g in 0 0.25 0.5 1; do $T cavity --re 1000 --n 128 --gamma $g; echo; done
} > docs/upwind_ablation.txt
