#!/usr/bin/env bash
# Download the Netlib LP test set (as gzipped MPS) from COIN-OR's Data-Netlib mirror into ./netlib
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p netlib
for n in afiro adlittle agg agg2 agg3 bandm beaconfd blend bnl1 bnl2 boeing1 boeing2 bore3d brandy capri cycle czprob d2q06c d6cube degen2 degen3 e226 etamacro fffff800 finnis fit1d fit1p fit2d forplan ganges gfrd-pnc greenbea greenbeb grow15 grow22 grow7 israel kb2 lotfi maros modszk1 nesm perold pilot pilot4 pilotnov recipe sc105 sc205 sc50a sc50b scagr25 scagr7 scfxm1 scfxm2 scfxm3 scorpion scrs8 scsd1 scsd6 scsd8 sctap1 sctap2 sctap3 seba share1b share2b shell ship04l ship04s ship08l ship08s ship12l ship12s sierra stair standata standgub standmps stocfor1 stocfor2 tuff wood1p woodw; do
  [ -f netlib/$n.mps.gz ] || curl -sf -o netlib/$n.mps.gz https://raw.githubusercontent.com/coin-or-tools/Data-Netlib/master/$n.mps.gz
done
mkdir -p netlib/mip
for n in p0033 p0201 p0548 lseu exmip1 galenet nw460 pack1 tp3 tp4; do
  [ -f netlib/mip/$n.mps ] || curl -sf -o netlib/mip/$n.mps https://raw.githubusercontent.com/coin-or-tools/Data-Sample/master/$n.mps
done
ls netlib | wc -l
