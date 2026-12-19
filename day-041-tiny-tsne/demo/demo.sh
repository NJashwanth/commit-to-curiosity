#!/usr/bin/env bash
# Walk through tiny-tsne on the 1,797 8x8 digits. Takes about 8 minutes on 4 cores.
# Run from day-041-tiny-tsne/ after `pip install -e ".[dev]"`; figures go to docs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs

step() { printf '\n== %s ==\n$ %s\n' "$1" "$2"; }

step "1. how one point picks its Gaussian width" "ttsne explain digits --point 0"
ttsne explain digits --point 0

step "2. embed all 1,797 digits with FFT-interpolated gradients" \
     "ttsne embed digits --plot docs/digits.png --gif docs/digits.gif --gif-every 20"
ttsne embed digits --plot docs/digits.png --gif docs/digits.gif --gif-every 20

step "3. how accurate is each way of computing the repulsion" "ttsne compare digits"
ttsne compare digits

step "4. what perplexity does" "ttsne sweep digits --perplexities 2 5 30 100 --plot docs/perplexity.png"
ttsne sweep digits --perplexities 2 5 30 100 --plot docs/perplexity.png

step "5. two runs that start 1e-12 apart" "ttsne chaos digits --plot docs/chaos.png"
ttsne chaos digits --plot docs/chaos.png

step "6. what the picture keeps and what it throws away" "ttsne myths --plot docs/myths.png"
ttsne myths --plot docs/myths.png
