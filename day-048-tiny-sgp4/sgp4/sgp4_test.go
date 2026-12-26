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
func compareCases(t *testing.T, keep func(*Satellite) bool) (n int, worst float64) {
	ref := readTcppver(t)
	cases := loadVerifyCases(t)
	if len(ref) != len(cases) {
		t.Fatalf("%d blocks for %d cases", len(ref), len(cases))
	}
	for ci, c := range cases {
		sat, err := NewSatellite(c.TLE, WGS72, 'i')
		if err == ErrDeepSpace || !keep(sat) {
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
	if worst > 1e-8 {
		t.Errorf("worst difference %g", worst)
	}
	return n, worst
}

func TestNearEarthAgainstTcppver(t *testing.T) {
	n, worst := compareCases(t, func(s *Satellite) bool { return !s.IsDeepSpace() })
	t.Logf("%d near-earth states, worst difference %.3g", n, worst)
	if n < 150 {
		t.Fatalf("only %d states", n)
	}
}

func TestDeepSpaceRefusedForNow(t *testing.T) {
	for _, c := range loadVerifyCases(t) {
		if c.TLE.MeanMotion < 1440.0/225.0 {
			if _, err := NewSatellite(c.TLE, WGS72, 'i'); err != ErrDeepSpace {
				t.Errorf("%s: %v", c.TLE.SatNum, err)
			}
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
