package sgp4

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type refState struct {
	cas  int
	t    float64
	err  int
	r, v [3]float64
}

func loadRefStates(t *testing.T) []refState {
	t.Helper()
	f, err := os.Open("../testdata/ref_states.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []refState
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		var s refState
		s.cas, _ = strconv.Atoi(fs[0])
		s.t, _ = strconv.ParseFloat(fs[1], 64)
		s.err, _ = strconv.Atoi(fs[2])
		for i := 0; i < 3; i++ {
			s.r[i], _ = strconv.ParseFloat(fs[3+i], 64)
			s.v[i], _ = strconv.ParseFloat(fs[6+i], 64)
		}
		out = append(out, s)
	}
	return out
}

// ulps is the distance between two floats in units in the last place.
func ulps(a, b float64) float64 {
	if a == b {
		return 0
	}
	ia, ib := int64(math.Float64bits(a)), int64(math.Float64bits(b))
	if ia < 0 {
		ia = math.MinInt64 - ia
	}
	if ib < 0 {
		ib = math.MinInt64 - ib
	}
	d := ia - ib
	if d < 0 {
		d = -d
	}
	return float64(d)
}

// compareRef runs every verification state through Go and reports how
// many come out bit for bit equal to the reference C++ and the largest
// difference in km (or km/s).
func compareRef(t *testing.T) (same, total int, worstKm float64, worstCase int) {
	cases := loadVerifyCases(t)
	refs := loadRefStates(t)
	sats := map[int]*Satellite{}
	for _, r := range refs {
		sat, ok := sats[r.cas]
		if !ok {
			sat, _ = NewSatellite(cases[r.cas].TLE, WGS72, 'i')
			sats[r.cas] = sat
		}
		pr, pv, err := sat.Propagate(r.t)
		if ErrorCode(err) != r.err {
			t.Errorf("case %d t=%v: error %d, reference %d", r.cas, r.t, ErrorCode(err), r.err)
			continue
		}
		if r.err != 0 && r.err != 6 {
			continue
		}
		total++
		eq := true
		for i := 0; i < 3; i++ {
			for _, p := range [][2]float64{{pr[i], r.r[i]}, {pv[i], r.v[i]}} {
				if p[0] != p[1] {
					eq = false
					if d := math.Abs(p[0] - p[1]); d > worstKm {
						worstKm, worstCase = d, r.cas
					}
				}
			}
		}
		if eq {
			same++
		}
	}
	return
}

func TestAgainstReferenceStates(t *testing.T) {
	same, total, worst, wc := compareRef(t)
	t.Logf("%d of %d states bit for bit equal to the C++; worst difference %.3g km (case %d)", same, total, worst, wc)
	if total != 669 {
		t.Errorf("%d states", total)
	}
	if worst > 2e-9 {
		t.Errorf("worst difference %g", worst)
	}
}

// With correctly rounded sin, cos, atan2 and pow, Go reproduces the
// reference C++ bit for bit except where glibc itself misrounds.
func TestAgainstReferenceStatesCorrectlyRounded(t *testing.T) {
	UseMath(CorrectlyRounded)
	defer UseMath(GoMath)
	same, total, worst, wc := compareRef(t)
	t.Logf("%d of %d states bit for bit equal to the C++; worst difference %.3g km (case %d)", same, total, worst, wc)
	// the 4 others each hold one cosine that glibc 2.39 rounds the wrong
	// way (see TestTraceDifferingStates and scripts/check_trace.py)
	if same < 665 || worst > 1e-11 {
		t.Errorf("%d same, worst %g", same, worst)
	}
}
