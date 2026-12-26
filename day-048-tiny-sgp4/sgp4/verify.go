package sgp4

import (
	"fmt"
	"strconv"
	"strings"
)

// VerifyCase is one element set of Vallado's verification file, with the
// time span (minutes from epoch) its results are printed over.
type VerifyCase struct {
	TLE               *TLE
	Start, Stop, Step float64
}

// VerifyPoint is one propagated state, or the error that ended a case.
type VerifyPoint struct {
	SatNum string
	T      float64
	R, V   [3]float64
	Err    int
}

// ParseVerifyFile reads SGP4-VER.TLE, whose line 2 carries a start, stop
// and step after column 69.
func ParseVerifyFile(text string) ([]VerifyCase, error) {
	var out []VerifyCase
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	for i := 0; i+1 < len(lines); i++ {
		if !strings.HasPrefix(lines[i], "1 ") || !strings.HasPrefix(lines[i+1], "2 ") {
			continue
		}
		l2 := lines[i+1]
		t, err := ParseTLE(lines[i], l2[:69])
		if err != nil {
			return nil, err
		}
		f := strings.Fields(l2[69:])
		if len(f) != 3 {
			return nil, fmt.Errorf("line %d: want start, stop and step", i+2)
		}
		var v [3]float64
		for k := range f {
			if v[k], err = strconv.ParseFloat(f[k], 64); err != nil {
				return nil, err
			}
		}
		out = append(out, VerifyCase{TLE: t, Start: v[0], Stop: v[1], Step: v[2]})
		i++
	}
	return out, nil
}

// RunVerify propagates one case the way Vallado's test driver does: the
// epoch first, then start to stop in steps, then the stop time if the
// steps missed it, stopping at the first error.
func RunVerify(c VerifyCase, grav Gravity, opsmode byte) []VerifyPoint {
	var out []VerifyPoint
	sat, err := NewSatellite(c.TLE, grav, opsmode)
	if err != nil {
		return append(out, VerifyPoint{SatNum: c.TLE.SatNum, Err: ErrorCode(err)})
	}
	add := func(t float64) bool {
		r, v, err := sat.Propagate(t)
		if err != nil {
			out = append(out, VerifyPoint{SatNum: c.TLE.SatNum, T: t, Err: ErrorCode(err)})
			return false
		}
		out = append(out, VerifyPoint{SatNum: c.TLE.SatNum, T: t, R: r, V: v})
		return true
	}
	if !add(0) {
		return out
	}
	ts := c.Start
	for ts <= c.Stop {
		if ts == c.Start && ts == 0.0 {
			ts += c.Step
			continue
		}
		if !add(ts) {
			return out
		}
		ts += c.Step
	}
	if ts-c.Stop < c.Step-1e-6 {
		add(c.Stop)
	}
	return out
}
