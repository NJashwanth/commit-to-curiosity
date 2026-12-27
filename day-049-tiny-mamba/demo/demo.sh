#!/usr/bin/env bash
# Train a Mamba and a Transformer of the same size on tinyshakespeare, sample
# from both, benchmark them per sequence length, and compare them.
# Usage: demo/demo.sh   (STEPS=1500 by default; PYTHON=python3)
# With both checkpoints already in runs/, it reuses them and prints their
# training logs; set RETRAIN=1 to train again.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PYTHON:-python3}
STEPS=${STEPS:-1500}
COMMON="--steps $STEPS --batch-size 16 --seq-len 128 --lr 3e-3 --min-lr 3e-4 --warmup 50 --eval-every 250 --eval-batches 8"
mkdir -p runs

echo "== training both models at the same time (2 threads each), $STEPS steps of 16 x 128 characters"
if [ -n "${RETRAIN:-}" ] || [ ! -f runs/mamba.npz ] || [ ! -f runs/transformer.npz ]; then
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $PY -m tinymamba train --model mamba --d-model 96 --n-layers 3 --d-state 16 \
  $COMMON --out runs/mamba.npz > runs/mamba.log 2>&1 &
m=$!
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $PY -m tinymamba train --model transformer --d-model 84 --n-layers 3 --n-heads 6 --mlp-ratio 3 \
  $COMMON --out runs/transformer.npz > runs/transformer.log 2>&1 &
t=$!
wait $m
wait $t
else
  echo "(reusing runs/mamba.npz and runs/transformer.npz)"
fi
echo "-- Mamba"; cat runs/mamba.log
echo "-- Transformer"; cat runs/transformer.log

echo
echo "== samples (temperature 0.8, seed 1)"
echo "-- Mamba"
$PY -m tinymamba sample runs/mamba.npz --prompt "ROMEO:" --n 400 --temperature 0.8 --seed 1
echo
echo "-- Transformer"
$PY -m tinymamba sample runs/transformer.npz --prompt "ROMEO:" --n 400 --temperature 0.8 --seed 1

echo
echo "== bench: one sequence, wall time and peak NumPy memory per length"
$PY -m tinymamba bench runs/mamba.npz runs/transformer.npz --seq-lens 128,256,512,1024,2048,4096 \
  --gen-contexts 128,512,2048,4096 --gen-tokens 32

echo "== compare on the same 20 held-out batches of 16 windows, at the training length and beyond it"
$PY -m tinymamba compare --mamba runs/mamba.npz --transformer runs/transformer.npz \
  --eval-seq-lens 128,512,1024 --gen-contexts 128,1024,4096
