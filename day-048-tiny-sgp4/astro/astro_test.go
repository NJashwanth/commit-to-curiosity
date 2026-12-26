package astro

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"tinysgp4/sgp4"
)

const d2r = math.Pi / 180

var refTLEs = map[string][2]string{
	"6251": {"1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
		"2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774"},
	"28057": {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
		"2 28057  98.7056 247.0779 0011229  94.5604 265.6983 14.27377345141405"},
	"23599": {"1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
		"2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555"},
	"21897": {"1 21897U 92011A   06176.02341244 -.00001273  00000-0 -13525-3 0  3044",
		"2 21897  62.1749 198.0096 7421690 253.0462  20.1561  2.01269994104880"},
}

func readRef(t *testing.T, kind string) [][]string {
	var out [][]string
	for _, f := range readRefFile(t, "../testdata/ref_astro.txt") {
		if f[0] == kind {
			out = append(out, f[1:])
		}
	}
	return out
}

func readRefFile(t *testing.T, path string) [][]string {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out [][]string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		out = append(out, strings.Fields(sc.Text()))
	}
	return out
}

func num(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		panic(err)
	}
	return v
}

func angDiff(a, b float64) float64 {
	d := math.Mod(a-b+540, 360) - 180
	return math.Abs(d)
}

// Sub-satellite points and look angles agree with Skyfield, which goes
// TEME -> GCRS -> ITRS through its own precession-nutation model, so the
// GMST-only shortcut here is the same rotation.
func TestAgainstSkyfield(t *testing.T) {
	obs := Deg(51.4769, -0.0005, 46)
	sats := map[string]*sgp4.Satellite{}
	var worstLat, worstAlt, worstEl, worstAz, worstRange, worstRR float64
	rows := readRef(t, "look")
	for _, f := range rows {
		sat := sats[f[0]]
		if sat == nil {
			tle, err := sgp4.ParseTLE(refTLEs[f[0]][0], refTLEs[f[0]][1])
			if err != nil {
				t.Fatal(err)
			}
			sat, _ = sgp4.NewSatellite(tle, sgp4.WGS72, 'i')
			sats[f[0]] = sat
		}
		jd, fr, dut1 := num(f[1]), num(f[2]), num(f[3])
		r, v, err := sat.PropagateJD(jd, fr)
		if err != nil {
			t.Fatal(err)
		}
		re, ve := TEMEToECEF(r, v, jd, fr+dut1/86400)
		g := ECEFToGeodetic(re)
		look := LookAngles(obs, re, ve)
		worstLat = math.Max(worstLat, math.Max(math.Abs(g.Lat/d2r-num(f[4])), angDiff(g.Lon/d2r, num(f[5]))))
		worstAlt = math.Max(worstAlt, math.Abs(g.Alt*1000-num(f[6])))
		worstEl = math.Max(worstEl, math.Abs(look.El/d2r-num(f[7])))
		if look.El > -80*d2r {
			worstAz = math.Max(worstAz, angDiff(look.Az/d2r, num(f[8])))
		}
		worstRange = math.Max(worstRange, math.Abs(look.Range-num(f[9])))
		worstRR = math.Max(worstRR, math.Abs(look.RangeRate-num(f[10])))
	}
	t.Logf("%d states: lat/lon %.2g deg, height %.2g m, elevation %.2g deg, azimuth %.2g deg, range %.2g km, range rate %.2g km/s",
		len(rows), worstLat, worstAlt, worstEl, worstAz, worstRange, worstRR)
	if len(rows) != 100 || worstLat > 1e-7 || worstAlt > 1e-3 || worstEl > 1e-9 || worstAz > 1e-8 || worstRange > 1e-6 || worstRR > 1e-7 {
		t.Error("too far from Skyfield")
	}
}

// Vallado's low precision Sun is within 0.01 deg of ERFA's over 1950 to
// 2050.
func TestSunAgainstERFA(t *testing.T) {
	worst := 0.0
	for _, f := range readRef(t, "sun") {
		s := SunMOD(num(f[0]), num(f[1]))
		ref := Vec{num(f[2]), num(f[3]), num(f[4])}
		worst = math.Max(worst, angle(s, ref)/d2r)
		if d := s.Norm() / AU; d < 0.983 || d > 1.017 {
			t.Errorf("distance %v AU", d)
		}
	}
	t.Logf("worst angle %.4f deg", worst)
	if worst > 0.01 {
		t.Errorf("Sun off by %v deg", worst)
	}
}

func TestGeodeticRoundTrip(t *testing.T) {
	for _, g := range []Geodetic{Deg(0, 0, 0), Deg(51.4769, -0.0005, 46), Deg(-89.999, 10, 5e6),
		Deg(89.9999999, 45, 0), Deg(-33.9, 151.2, 4e7), Deg(60, 179.9, -100)} {
		back := ECEFToGeodetic(g.ToECEF())
		if math.Abs(back.Lat-g.Lat) > 1e-13 || angDiff(back.Lon/d2r, g.Lon/d2r) > 1e-11 || math.Abs(back.Alt-g.Alt) > 1e-8 {
			t.Errorf("%v -> %v", g, back)
		}
	}
	pole := ECEFToGeodetic(Vec{0, 0, 7000})
	if pole.Lat != math.Pi/2 || math.Abs(pole.Alt-(7000-WGS84A*(1-WGS84F))) > 1e-9 {
		t.Errorf("pole %v", pole)
	}
	south := ECEFToGeodetic(Vec{0, 0, -6400})
	if south.Lat != -math.Pi/2 {
		t.Errorf("south pole %v", south)
	}
}

func TestFrameRoundTripAndRotation(t *testing.T) {
	r := Vec{-6045, -3490, 2500}
	v := Vec{-3.457, 6.618, 2.533}
	re, ve := TEMEToECEF(r, v, 2460000.5, 0.3)
	r2, v2 := ECEFToTEME(re, ve, 2460000.5, 0.3)
	if r2.Sub(r).Norm() > 1e-9 || v2.Sub(v).Norm() > 1e-12 {
		t.Fatalf("%v %v", r2, v2)
	}
	if math.Abs(re.Norm()-r.Norm()) > 1e-9 {
		t.Fatal("rotation changed length")
	}
	// a point fixed in TEME moves west in the Earth-fixed frame at the
	// sidereal rate
	_, vs := TEMEToECEF(Vec{7000, 0, 0}, Vec{}, 2460000.5, 0)
	if math.Abs(vs.Norm()-7000*7.2921158553e-5) > 1e-9 {
		t.Fatalf("frame velocity %v", vs.Norm())
	}
	th, rate := GMST82(2451545.0, 0)
	if math.Abs(th/d2r-280.46061837) > 1e-6 || math.Abs(rate-7.2921158553e-5) > 1e-13 {
		t.Fatalf("GMST %v %v", th/d2r, rate)
	}
	// agrees with sgp4's single-number version
	if g := sgp4.GSTime(2459000.5 + 0.25); math.Abs(g-func() float64 { a, _ := GMST82(2459000.5, 0.25); return a }()) > 1e-9 {
		t.Fatalf("GSTime %v", g)
	}
}

func TestLookOverhead(t *testing.T) {
	obs := Deg(10, 20, 0)
	up := Geodetic{obs.Lat, obs.Lon, 500}.ToECEF()
	l := LookAngles(obs, up, Vec{})
	if math.Abs(l.El-math.Pi/2) > 1e-9 || math.Abs(l.Range-500) > 1e-9 || l.RangeRate != 0 {
		t.Fatalf("%+v", l)
	}
	north := Deg(11, 20, 0).ToECEF()
	if l := LookAngles(obs, north, Vec{}); angDiff(l.Az/d2r, 0) > 1 {
		t.Fatalf("north %v", l.Az/d2r)
	}
	west := Deg(10, 19, 0).ToECEF()
	if l := LookAngles(obs, west, Vec{}); angDiff(l.Az/d2r, 270) > 1 {
		t.Fatalf("west %v", l.Az/d2r)
	}
}

func TestShadow(t *testing.T) {
	sun := Vec{AU, 0, 0}
	if s, f := Shadow(Vec{7000, 0, 0}, sun); s != Sunlit || f != 1 {
		t.Fatal("day side")
	}
	if s, f := Shadow(Vec{-7000, 0, 0}, sun); s != Umbra || f != 0 {
		t.Fatal("night side")
	}
	if s, _ := Shadow(Vec{0, 7000, 0}, sun); s.String() != "sunlit" {
		t.Fatal("terminator, above it")
	}
	// walk across the shadow edge: sunlit, then penumbra with a falling
	// fraction, then umbra
	prev := 1.0
	seen := map[Illumination]bool{}
	for y := 6600.0; y > 6100; y -= 0.5 {
		s, f := Shadow(Vec{-3000, y, 0}, sun)
		seen[s] = true
		if f > prev+1e-12 {
			t.Fatalf("fraction rose at %v: %v > %v", y, f, prev)
		}
		prev = f
	}
	if !seen[Sunlit] || !seen[Penumbra] || !seen[Umbra] {
		t.Fatalf("states seen %v", seen)
	}
	if Penumbra.String() != "penumbra" || Umbra.String() != "umbra" {
		t.Fatal("names")
	}
}
