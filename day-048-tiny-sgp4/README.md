# Day 048: tiny-sgp4

**Date:** 2026-12-26

## What it does

SGP4 and SDP4, the propagators every two-line element set (TLE) is made for, written from scratch in Go with the standard library only, plus the rest of the way to "when can I see it": Earth-fixed coordinates, latitude, longitude and height, azimuth and elevation from a place on the ground, the Sun, the Earth's shadow and pass prediction. All 33 of David Vallado's verification cases end the way the reference C++ does (the same 7 error codes in the same order), and with the small library of correctly rounded `sin`, `cos`, `atan2` and `pow` built here, 665 of the 669 verification states are bit for bit equal to the C++. Each of the other 4 holds exactly one cosine that glibc rounds the wrong way.

```
$ tsgp passes demo/demosats.tle -sat 99901 -lat 51.4769 -lon -0.0005 -alt 46 -days 2 -visible
rise 2026-12-27 05:17:26 UTC az 242 WSW | peak 05:20:44 el 61.5 az 161 SSE range    472 km | set 05:24:03 az  81 E   | visible 2.2 min, umbra at peak
rise 2026-12-27 06:54:07 UTC az 272 W   | peak 06:57:28 el 85.0 az   1 N   range    421 km | set 07:00:49 az  91 E   | visible 6.2 min, sunlit at peak
rise 2026-12-28 04:29:05 UTC az 231 SW  | peak 04:32:18 el 46.4 az 156 SSE range    563 km | set 04:35:31 az  82 E   | visible 0.2 min, umbra at peak
rise 2026-12-28 06:05:36 UTC az 266 W   | peak 06:08:57 el 86.4 az 356 N   range    420 km | set 06:12:18 az  86 E   | visible 4.2 min, sunlit at peak
4 passes above 10 deg in 2.0 days
$ tsgp verify -math cr -ref testdata/tcppver.out testdata/SGP4-VER.TLE
33 cases, 666 states, 7 ended in errors (codes 1 1 6 6 4 3 6)
worst difference from tcppver.out: position 1.15e-07 km, velocity 5e-10 km/s
```

The demo satellites are made up (Celestrak was out of reach from the build machine); the orbits are typical ones, and the observer is the Royal Observatory at Greenwich.

## Why I built it

Every satellite tracker, ham radio pass predictor and "look up, the ISS is overhead" app runs SGP4, a 1970s analytical theory that NORAD still fits its public element sets to. It is a good kind of code to port: about a thousand lines of dense arithmetic, with a test file of expected outputs, where any mistake shows up as kilometres. The real question I ended up chasing was a different one. After the port matched Vallado's file to its printed decimals, only 43 of 669 states were bit for bit equal to the C++ running on the same machine. Every operation in SGP4 is IEEE 754 arithmetic except four functions, so the question was whether those four explain all of it.

## Tech used

- Go 1.27, standard library only (`math/big` only for building constants)
- The reference: Vallado's `SGP4.cpp` from the python sgp4 2.27 source distribution, run through its C++ extension (WGS-72, improved mode), linked against glibc 2.39's libm
- Vallado's `SGP4-VER.TLE` and `tcppver.out` (shipped with python sgp4, MIT license) in `testdata/`
- Skyfield 1.x for look angles and pass times, astropy/ERFA for the Sun, mpmath at 200 bits for correctly rounded function values
- Python scripts in `scripts/` that regenerate every reference file

## How to run

```bash
cd day-048-tiny-sgp4
go build -o tsgp ./cmd/tsgp

./tsgp info demo/demosats.tle                       # period, perigee, apogee, SGP4 or SDP4, resonance
./tsgp prop FILE -sat 25544 -from 0 -to 1440 -step 60   # TEME states, minutes from epoch
./tsgp prop FILE -sat 25544 -math cr -grav wgs84     # correctly rounded math, another gravity model
./tsgp passes FILE -sat 25544 -lat 51.48 -lon 0 -alt 46 -start 2026-12-26T00:00:00Z -days 3 -min 10 [-visible] [-dut1 0.09]
./tsgp track FILE -sat 25544 -minutes 95 -step 5     # sub-satellite point and shadow
./tsgp verify -ref testdata/tcppver.out testdata/SGP4-VER.TLE

go test ./...                                        # 36 tests
go test -coverpkg=./... -coverprofile=c.out ./... && go tool cover -func=c.out | tail -1   # 96.4%
bash demo/demo.sh                                    # the walkthrough in demo/output.txt

# the studies (python3 -m venv v && v/bin/pip install sgp4 skyfield astropy mpmath)
python scripts/make_catalog.py 20000 > /tmp/catalog.tle
python scripts/ref_catalog.py /tmp/catalog.tle /tmp/catalog.ref
go run ./cmd/catstudy /tmp/catalog.tle /tmp/catalog.ref            # docs/catalog.txt
TSGP_TRACE=/tmp/trace.txt go test ./sgp4 -run TraceDiffering && python scripts/check_trace.py /tmp/trace.txt
```

Files with several element sets take `-sat` as a catalog number (Alpha-5 like `A0001` works) or a name.

## How SGP4 works

A TLE is not a position. It is a set of mean elements (inclination, right ascension of the ascending node, eccentricity, argument of perigee, mean anomaly, mean motion) plus a drag term, B\*, all fitted by least squares so that SGP4, and only SGP4, reproduces the observed tracks. Feed the same numbers to a Kepler solver and you are off by kilometres; feed them to SGP4 and you are usually within a kilometre or two near the epoch.

1. **Reading the lines.** The format is 80-column punch cards: fixed columns, an implied decimal point in the eccentricity, and two fields written like `-11606-4` for -0.11606e-4. The reference code rewrites those characters and runs `sscanf`; here they are parsed by column, and the epoch goes through Vallado's `days2mdhms` and `jday` so its rounding is the same. Every derived field of all 33 verification sets comes out bit for bit equal.
2. **Un-Kozai the mean motion (`initl`).** The mean motion in a TLE is Kozai's. SGP4 wants Brouwer's, so it recovers the original semi-major axis with one iteration of a series in J2, and with it the Greenwich sidereal time at epoch.
3. **Drag and gravity coefficients (`sgp4init`).** The atmosphere is a power law density with a reference height of 120 km and a parameter s = 78 km, lowered for perigees under 156 km and fixed at 20 km under 98 km. From that come C1 to C5 and the secular rates of the mean anomaly, perigee and node from J2 and J4. Under 220 km perigee the terms of degree 3 and up (D2 to D4) are dropped ("simplified drag"). The C++ propagates once to epoch at the end of the initialisation and keeps whatever error that leaves behind; so does this.
4. **Propagate (`sgp4`).** Secular gravity and drag move the mean elements along, and drag shrinks the semi-major axis as a = a0 (1 - C1 t - D2 t^2 - D3 t^3 - D4 t^4)^2. Long period terms from J3 come next, then Kepler's equation in the modified form SGP4 uses, solved by a Newton iteration capped at 10 steps and damped to 0.95 rad, then short period J2 corrections to radius, argument of latitude, node and inclination, and finally the unit vectors that give position and velocity in TEME, the true equator, mean equinox frame of date.
5. **Deep space (SDP4).** Orbits with a period of 225 minutes or more switch on Hujsak's deep space theory. `dscom` works out the Sun's and Moon's geometry at epoch from fixed series, `dpper` adds their long period periodics (using Lyddane's form below 0.2 rad of inclination, where the node is ill-defined), and `dsinit` sets the lunar-solar secular rates. Satellites near one revolution per day (geostationary) or two (Molniya, eccentricity 0.5 or more) also resonate with the Earth's tesseral harmonics; `dspace` integrates that resonance with an Euler-Maclaurin method in fixed 720-minute steps from epoch, keeping its state between calls and restarting from epoch when time moves backwards past it.
6. **Errors.** Mean eccentricity outside 0 to 1 is error 1, a negative mean motion error 2, a perturbed eccentricity outside 0 to 1 error 3, a negative semi-latus rectum error 4, and a radius under one Earth radius error 6 (the C++ still returns the vectors).

## From TEME to the sky

- **Earth-fixed.** TEME turns into the Earth-fixed frame by one rotation about the pole through the 1982 Greenwich mean sidereal time of UT1 (the day fraction kept apart so the angle stays exact); velocity also loses omega x r. Polar motion, at most about 15 m on the ground, is left out.
- **Latitude, longitude, height.** WGS-84, by iterating on the geodetic latitude to 1e-15 rad.
- **Where to look.** The satellite minus the observer, rotated into south-east-zenith: azimuth from north through east, elevation, range and range rate.
- **Sun and shadow.** Vallado's low precision Sun (about 0.01 deg), and the Earth's shadow from the angular radii of the Sun and the Earth as seen from the satellite and the angle between them: sunlit, penumbra (with the visible fraction of the disc) or umbra.
- **Passes.** Elevation is sampled every minute (or a hundredth of the period), every local maximum is refined by golden section search, the ones above the threshold become passes, and the rise and set are bisected to a microsecond. Refining maxima first means a grazing pass that peaks between two samples below the threshold is not missed. A pass is visible when the satellite is sunlit while the Sun is 6 deg or more below the horizon.

## Why Go and the C++ disagree in the last bits

Everything SGP4 does is addition, subtraction, multiplication, division, square roots, `fmod` and `floor`, which IEEE 754 defines exactly, plus `sin`, `cos`, `atan2` and `pow`, which it does not. Go's math package and glibc both promise "within about an ulp", and on 16,000 random arguments checked against mpmath at 200 bits Go's functions round the wrong way 737 (sin) to 1,899 (pow) times while glibc's do 9 times. So two programs doing identical arithmetic still part ways at the first transcendental call, which in SGP4 is in the initialisation.

`crmath` evaluates the four functions in double-double arithmetic (about 106 bits, products formed exactly with FMA) and rounds once at the end:

- **sin and cos:** reduce by pi/2 carried to 210 bits, then Taylor series to 1e-34 on [-pi/4, pi/4].
- **atan2:** atan(t) = atan(c) + atan((t - c) / (1 + t c)) with c = i/64 and a 65-entry table built by argument halving, then the quadrant.
- **pow:** exp(y log x), with log from a double estimate refined by one Newton step and exp by 2^k scaling and ten squarings.

It is never wrong on those 16,000 values. With `sgp4.UseMath(sgp4.CorrectlyRounded)` the propagator matches the C++ bit for bit on 665 of 669 verification states instead of 43, and logging every function call for the last 4 (`TestTraceDifferingStates`, `scripts/check_trace.py`) finds one cosine in each where glibc 2.39 is the one that is off. It costs: `crmath.Sin` takes 400 ns against Go's 7 ns.

## Results

### Vallado's verification

| | states | bit for bit with the C++ | worst difference |
|---|---|---|---|
| Go's math | 669 | 43 | 1.3e-9 km |
| correctly rounded | 669 | 665 | 5.5e-12 km |

Against `tcppver.out` itself every near-earth state matches its 8 printed decimals and deep space states are within 1.2e-7 km; that file was printed by another compiler and libm, and the C++ built here differs from it just as much.

### 20,000 orbits (`docs/catalog.txt`)

A seeded synthetic catalog (Celestrak was out of reach from the build machine) of LEO, eccentric LEO, MEO, GPS-like, Molniya, GEO, GTO and HEO orbits, each propagated at 9 instants from a day before epoch to ten years after:

- **Go's math:** 10.1% of 173,386 states bit for bit equal to the C++; the worst is 18 m, a decaying LEO a year out where small differences grow.
- **Correctly rounded:** 98.9% bit for bit; all but 17 within a micrometre; the worst 1.2 mm, ten years out. That rate fits glibc misrounding about 1 call in 1,800 and SGP4 making a few dozen calls per state.
- **Error codes** agree in all 6,582 states that end in one.
- **Runaway states:** 32 states sit beyond a million km with no error code at all, in both programs. When the drag polynomial 1 - C1 t - D2 t^2 ... passes through zero, the semi-major axis, which goes as its square, grows again: a satellite that has already given error 6 at two years is 6.3 billion km away at ten.
- **Speed:** 446 ns per near-earth propagation for the C++, 608 ns for tiny-sgp4 with Go's math and 7.9 us with crmath.

### Against Skyfield and ERFA

- **Look angles:** 100 states of four satellites seen from Greenwich agree with Skyfield (which goes TEME to GCRS to ITRS through its own precession and nutation) to 2e-8 deg in latitude and longitude, 5 micrometres in height, 8.9e-11 deg in elevation and 3.4e-8 km/s in range rate.
- **Pass times:** all 138 rises, culminations and sets over three days of three satellites agree to 0.24 s, which is Skyfield's own resolution: it refines events to half a second, and its altitude at its own rise and set times is up to 0.023 deg away from the 10 deg asked for.
- **The Sun** is within 0.0092 deg of ERFA's from 1950 to 2050.

### Tests

36 tests at 96.4% statement coverage: every field of the parsed element sets, every verification state against `tcppver.out` and against the C++, the error codes, the resonance classes and the integrator restart, the AFSPC mode, crmath against mpmath and its special cases, look angles, passes and the Sun against Skyfield and ERFA, the shadow, the CLI and the catalog study.

## What I learned

- A TLE is only meaningful through SGP4: the elements are fitted to the model, not to the orbit.
- Matching to printed decimals is easy; matching to the bit is a statement about the libm. Every number in SGP4 is exactly specified except four functions, and swapping those four for correctly rounded ones took Go from 43 to 665 identical states out of 669.
- glibc is not correctly rounded either: its functions aim for under an ulp, and on random arguments they misround about 1 call in 1,800, which is what keeps 1.1% of SGP4 states from matching.
- SGP4's drag model has no floor. Past the point where it should say "decayed", it can quietly turn around and fling the satellite out of the solar system.
- Skyfield's events are good to half a second, not a millisecond; to check pass times you have to know your reference's resolution.
- The 720-minute resonance integrator keeps state between calls, so the answer for a time depends only on that time, but the cost depends on the previous call.

## Ideas to extend

- Match glibc exactly instead: port its sin and cos (the IBM Accurate Mathematical Library fast paths) to see whether 669 of 669 is reachable.
- Read OMM (CCSDS JSON/XML) as well as TLEs, and fit a TLE to a set of observed positions with differential correction.
- Polar motion and UT1 from IERS bulletins, and atmospheric refraction near the horizon.
- Magnitudes for visible passes from the phase angle and a standard magnitude.
- A conjunction screen: closest approaches between every pair in a catalog.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
