#!/usr/bin/env bash
# The lattice Boltzmann studies behind docs/: the cavity cross-check and the
# Schafer-Turek cylinder grid study.
set -euo pipefail
cd "$(dirname "$0")/.."
T=./target/release/tfl
mkdir -p docs
{
  for re in 100 1000; do $T lbm-cavity --re $re --n 128 --lid 0.1; echo; done
} > docs/lbm_cavity.txt
{
  for d in 10 20 40; do $T cylinder --case 2d1 --d $d; echo; done
  for d in 10 20 40; do $T cylinder --case 2d1 --d $d --staircase; echo; done
  $T cylinder --case 2d1 --d 20 --bgk; echo
} > docs/cylinder_2d1.txt
{
  $T cylinder --case 2d2 --d 20 --t-end 12; echo
  $T cylinder --case 2d2 --d 20 --t-end 12 --umax 0.05; echo
  $T cylinder --case 2d2 --d 20 --t-end 12 --staircase; echo
  $T cylinder --case 2d2 --d 40 --t-end 12 --png docs/cylinder_2d2.png --svg docs/cylinder_2d2_forces.svg; echo
} > docs/cylinder_2d2.txt
