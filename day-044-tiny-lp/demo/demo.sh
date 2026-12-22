#!/usr/bin/env bash
# tiny-lp demo. Needs ./scripts/fetch_netlib.sh to have been run for the Netlib parts.
set -uo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
T=./target/release/tlp
REF=docs/highs_ref.txt
say() { printf '\n== %s\n' "$*"; }

say "1. A small production plan in the text format, solved and checked independently"
cat examples/factory.lp
$T check examples/factory.lp --print

say "2. The same problem read back from MPS"
$T convert examples/factory.lp /tmp/factory.mps && head -12 /tmp/factory.mps

say "3. Ten Netlib problems against HiGHS (objective, iterations, independent KKT check)"
$T suite netlib/afiro.mps.gz netlib/adlittle.mps.gz netlib/blend.mps.gz netlib/bandm.mps.gz netlib/degen2.mps.gz \
  netlib/d6cube.mps.gz netlib/pilot4.mps.gz netlib/perold.mps.gz netlib/tuff.mps.gz netlib/woodw.mps.gz --ref $REF

say "4. Degeneracy: d6cube with the primal alone (10 s limit) and with the dual"
$T info netlib/d6cube.mps.gz
$T solve netlib/d6cube.mps.gz --primal --time 10 | head -3
$T solve netlib/d6cube.mps.gz --dual | head -3

say "5. Scaling: pilot4 with and without power-of-two geometric scaling"
$T info netlib/pilot4.mps.gz | tail -1
$T solve netlib/pilot4.mps.gz | head -3
$T solve netlib/pilot4.mps.gz --no-scale | head -3

say "6. An infeasible problem and its Farkas certificate"
$T check netlib/mip/galenet.mps --relax

say "7. Mixed-integer: p0033 with and without Gomory cuts"
$T solve netlib/mip/p0033.mps
$T solve netlib/mip/p0033.mps --no-cuts
$T solve netlib/mip/p0033.mps --no-cuts --no-heuristics --most-fractional --depth-first | head -4

say "8. The MPS default that changes an answer: three of nw460's nine integers have no BOUNDS line"
echo "integer columns: 9, with a BV bound: $(grep -c '^ BV' netlib/mip/nw460.mps); unbounded integers are read as binary"
$T solve netlib/mip/nw460.mps | head -2
grep nw460 $REF

say "9. The COIN-OR sample MIPs against HiGHS"
$T suite netlib/mip --ref $REF

say "10. Generated problems against HiGHS (one of each kind)"
$T suite netlib/gen/knapsack-50-s3.mps netlib/gen/setcover-40-s1.mps netlib/gen/facility-30-s1.mps \
  netlib/gen/binpack-14-s2.mps netlib/gen/assignment-40-s1.mps netlib/gen/transport-80-s1.mps netlib/gen/randlp-300-s1.mps --ref $REF
grep -E "knapsack-50-s3|setcover-40-s1|binpack-14-s2" $REF | awk '{print "  HiGHS", $1, $7 " s", $8, "nodes"}'

say "11. All 84 Netlib problems"
$T suite netlib --ref $REF | tail -1
