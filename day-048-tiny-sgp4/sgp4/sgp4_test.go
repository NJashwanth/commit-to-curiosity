package sgp4

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type tcppLine struct {
	t    float64
	r, v [3]float64
}

// readTcppver reads Vallado's tcppver.out into states per satellite.
func readTcppver(t *testing.T) [][]tcppLine {
	t.Helper()
	f, err := os.Open("../testdata/tcppver.out")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out [][]tcppLine
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		if len(fs) == 2 && fs[1] == "xx" {
			out = append(out, nil)
			continue
		}
		if len(fs) < 7 {
			continue
		}
		var l tcppLine
		v := make([]float64, 7)
		for i := range v {
			v[i], _ = strconv.ParseFloat(fs[i], 64)
		}
		l.t = v[0]
		copy(l.r[:], v[1:4])
		copy(l.v[:], v[4:7])
		out[len(out)-1] = append(out[len(out)-1], l)
	}
	return out
}

func loadVerifyCases(t *testing.T) []VerifyCase {
	t.Helper()
	b, err := os.ReadFile("../testdata/SGP4-VER.TLE")
	if err != nil {
		t.Fatal(err)
	}
	cases, err := ParseVerifyFile(string(b))
	if err != nil {
		t.Fatal(err)
	}
	return cases
}

// compareCases checks every printed state of the chosen cases against
// tcppver.out, which gives positions and velocities to 8 decimals.
func compareCases(t *testing.T, keep func(*Satellite) bool, tol float64) (n int, worst float64) {
	ref := readTcppver(t)
	cases := loadVerifyCases(t)
	if len(ref) != len(cases) {
		t.Fatalf("%d blocks for %d cases", len(ref), len(cases))
	}
	for ci, c := range cases {
		sat, _ := NewSatellite(c.TLE, WGS72, 'i')
		if !keep(sat) {
			continue
		}
		pts := RunVerify(c, WGS72, 'i')
		want := ref[ci]
		k := 0
		for _, p := range pts {
			if p.Err != 0 {
				if p.T == 0 {
					k++ // the driver repeats the previous line for a failed epoch
				}
				continue
			}
			if k >= len(want) {
				t.Fatalf("%s: more states than tcppver.out", c.TLE.SatNum)
			}
			w := want[k]
			k++
			if math.Abs(w.t-p.T) > 1e-7 {
				t.Fatalf("%s: time %v, want %v", c.TLE.SatNum, p.T, w.t)
			}
			for i := 0; i < 3; i++ {
				worst = math.Max(worst, math.Abs(p.R[i]-w.r[i]))
				worst = math.Max(worst, math.Abs(p.V[i]-w.v[i]))
			}
			n++
		}
		if k != len(want) {
			t.Errorf("%s: %d states, tcppver.out has %d", c.TLE.SatNum, k, len(want))
		}
	}
	if worst > tol {
		t.Errorf("worst difference %g", worst)
	}
	return n, worst
}

func TestNearEarthAgainstTcppver(t *testing.T) {
	n, worst := compareCases(t, func(s *Satellite) bool { return !s.IsDeepSpace() }, 1e-8)
	t.Logf("%d near-earth states, worst difference %.3g", n, worst)
	if n < 150 {
		t.Fatalf("only %d states", n)
	}
}

func TestDeepSpaceAgainstTcppver(t *testing.T) {
	n, worst := compareCases(t, func(s *Satellite) bool { return s.IsDeepSpace() }, 2e-7)
	t.Logf("%d deep-space states, worst difference %.3g", n, worst)
	if n < 450 {
		t.Fatalf("only %d states", n)
	}
}

// tcppver.out was printed by a different compiler and math library, so
// deep space states, which call sin and cos thousands of times in the
// resonance integrator, differ from it by up to 1.2e-7 km. The reference
// C++ built here agrees with Go to 2e-9 km (see ref_test.go).

// The verification file ends seven cases with an error; the codes and
// their order are part of the reference output.
func TestVerificationErrors(t *testing.T) {
	var got []int
	for _, c := range loadVerifyCases(t) {
		for _, p := range RunVerify(c, WGS72, 'i') {
			if p.Err != 0 {
				got = append(got, p.Err)
			}
		}
	}
	want := []int{1, 1, 6, 6, 4, 3, 6}
	if len(got) != len(want) {
		t.Fatalf("errors %v, want %v", got, want)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("errors %v, want %v", got, want)
		}
	}
}

// A low perigee satellite: perigee under 220 km switches to the
// simplified drag model, and propagating long enough decays the orbit.
func TestSimplifiedDragAndDecay(t *testing.T) {
	for _, c := range loadVerifyCases(t) {
		if c.TLE.SatNum != "28350" {
			continue
		}
		sat, err := NewSatellite(c.TLE, WGS72, 'i')
		if err != nil || !sat.SimplifiedDrag() || sat.IsDeepSpace() || sat.Resonance() != 0 {
			t.Fatalf("%v %v", err, sat.SimplifiedDrag())
		}
		_, _, err = sat.Propagate(1e5)
		if ErrorCode(err) == 0 {
			t.Fatal("should decay")
		}
		if e := err.Error(); e == "" {
			t.Fatal("empty message")
		}
		return
	}
	t.Fatal("28350 not found")
}

// Resonance classes and the integrator restart: propagating backwards
// after going forwards has to give the same state as propagating
// backwards from a fresh start.
func TestResonanceAndRestart(t *testing.T) {
	kinds := map[string]int{}
	for _, c := range loadVerifyCases(t) {
		sat, err := NewSatellite(c.TLE, WGS72, 'i')
		if err != nil || !sat.IsDeepSpace() {
			continue
		}
		kinds[c.TLE.SatNum] = sat.Resonance()
		if sat.Resonance() == 0 {
			continue
		}
		fresh, _ := NewSatellite(c.TLE, WGS72, 'i')
		want, _, err1 := fresh.Propagate(-3000)
		sat.Propagate(5000)
		got, _, err2 := sat.Propagate(-3000)
		if (err1 == nil) != (err2 == nil) || got != want {
			t.Errorf("%s: restart gives %v, fresh %v", c.TLE.SatNum, got, want)
		}
	}
	if kinds["08195"] != 2 || kinds["09880"] != 2 || kinds["21897"] != 2 || kinds["14128"] != 1 || kinds["04632"] != 0 {
		t.Errorf("resonance classes %v", kinds)
	}
}

// AFSPC mode only differs from improved mode at low inclination deep
// space, where Lyddane's modification wraps the node into 0..2 pi.
func TestOpsModes(t *testing.T) {
	differ := 0
	for _, c := range loadVerifyCases(t) {
		a, errA := NewSatellite(c.TLE, WGS72, 'a')
		i, errI := NewSatellite(c.TLE, WGS72, 'i')
		if errA != nil || errI != nil {
			continue
		}
		ra, _, _ := a.Propagate(c.Stop)
		ri, _, _ := i.Propagate(c.Stop)
		if ra != ri {
			differ++
			// Lyddane's branch is taken on the perturbed inclination, which
			// for 20413 (12.4 deg) dips under 0.2 rad
			if a.Inclo >= 0.25 || !a.IsDeepSpace() {
				t.Errorf("%s differs between modes", c.TLE.SatNum)
			}
		}
	}
	t.Logf("%d cases differ between opsmode a and i", differ)
}

func TestFromElementsAndJD(t *testing.T) {
	c := loadVerifyCases(t)[0]
	a, _ := NewSatellite(c.TLE, WGS72, 'i')
	b, err := NewSatelliteFromElements(WGS72, 'i', a.SatNum, a.Epoch, a.BStar, a.NDot, a.NDDot,
		a.Ecco, a.ArgPo, a.Inclo, a.Mo, a.NoKozai, a.NodeO)
	if err != nil {
		t.Fatal(err)
	}
	ra, _, _ := a.Propagate(1000)
	rb, _, _ := b.Propagate(1000)
	if ra != rb {
		t.Fatalf("%v != %v", ra, rb)
	}
	rj, _, _ := a.PropagateJD(a.JDEpoch, a.JDEpochF+1000.0/1440.0)
	for i := range rj {
		if math.Abs(rj[i]-ra[i]) > 1e-6 {
			t.Fatalf("JD propagation %v vs %v", rj, ra)
		}
	}
	if a.A <= 1 || a.AltP >= a.AltA {
		t.Fatalf("semi-major axis %v, apogee %v, perigee %v", a.A, a.AltA, a.AltP)
	}
}
