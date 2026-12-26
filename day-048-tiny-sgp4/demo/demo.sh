#!/usr/bin/env bash
# tiny-sgp4 demo. Run from day-048-tiny-sgp4/: bash demo/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
go build -o /tmp/tsgp ./cmd/tsgp

say() { printf '\n== %s\n' "$*"; }

say "Vallado's 33 verification cases against tcppver.out, with Go's math and correctly rounded math"
/tmp/tsgp verify -ref testdata/tcppver.out testdata/SGP4-VER.TLE
/tmp/tsgp verify -math cr -ref testdata/tcppver.out testdata/SGP4-VER.TLE

say "...and against the reference C++ built here, bit for bit"
go test ./sgp4 -run 'States' -v | grep 'bit for bit' | sed 's/^ *ref_test.go:[0-9]*: //'

say "The four made-up demo satellites (epoch 2026-12-26 12:00 UTC)"
/tmp/tsgp info demo/demosats.tle

say "DEMOSAT-1 (ISS-like) over the Royal Observatory, Greenwich, the next two days, passes you could see"
/tmp/tsgp passes demo/demosats.tle -sat 99901 -lat 51.4769 -lon -0.0005 -alt 46 -days 2 -visible

say "Every pass above 10 degrees in the first day"
/tmp/tsgp passes demo/demosats.tle -sat 99901 -lat 51.4769 -lon -0.0005 -alt 46 -days 1

say "DEMOSAT-4 (Molniya) seen from Greenwich: long, high passes near apogee"
/tmp/tsgp passes demo/demosats.tle -sat 99904 -lat 51.4769 -lon -0.0005 -alt 46 -days 1 -min 20

say "DEMOSAT-3 (geostationary at 80 W) barely moves in a day"
/tmp/tsgp track demo/demosats.tle -sat 99903 -minutes 1440 -step 360

say "DEMOSAT-2 (sun-synchronous) ground track for one orbit, in and out of the Earth's shadow"
/tmp/tsgp track demo/demosats.tle -sat 99902 -minutes 95 -step 5

say "A high-drag LEO from the test catalog decays (error 6) within two years, yet at later times SGP4 gives no error and flings it past the Moon, because a = a0 (1 - C1 t - ...)^2 grows again"
/tmp/tsgp prop testdata/catalog200.tle -sat 11 -from 0 -to 730500 -step 730500
for t in 1000000 2000000 3000000 3652500; do
  /tmp/tsgp prop testdata/catalog200.tle -sat 11 -from $t -to $t
done
