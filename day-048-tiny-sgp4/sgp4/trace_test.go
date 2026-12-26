package sgp4

import (
	"fmt"
	"os"
	"testing"

	"tinysgp4/crmath"
)

// TestTraceDifferingStates writes every elementary function call made
// while propagating the verification states that still differ from the
// C++ with correctly rounded math. scripts/check_trace.py then asks glibc
// and mpmath about each call. Run with TSGP_TRACE=/tmp/trace.txt.
func TestTraceDifferingStates(t *testing.T) {
	path := os.Getenv("TSGP_TRACE")
	if path == "" {
		t.Skip("set TSGP_TRACE to a file to write the trace")
	}
	UseMath(CorrectlyRounded)
	defer UseMath(GoMath)
	cases := loadVerifyCases(t)
	refs := loadRefStates(t)
	out, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	for _, r := range refs {
		if r.err != 0 && r.err != 6 {
			continue
		}
		var log []string
		mSin = func(x float64) float64 {
			v := crmath.Sin(x)
			log = append(log, fmt.Sprintf("sin %v %v", x, v))
			return v
		}
		mCos = func(x float64) float64 {
			v := crmath.Cos(x)
			log = append(log, fmt.Sprintf("cos %v %v", x, v))
			return v
		}
		mAtan2 = func(y, x float64) float64 {
			v := crmath.Atan2(y, x)
			log = append(log, fmt.Sprintf("atan2 %v %v %v", y, x, v))
			return v
		}
		mPow = func(x, y float64) float64 {
			v := crmath.Pow(x, y)
			log = append(log, fmt.Sprintf("pow %v %v %v", x, y, v))
			return v
		}
		sat, _ := NewSatellite(cases[r.cas].TLE, WGS72, 'i')
		log = nil
		pr, pv, _ := sat.Propagate(r.t)
		if pr != r.r || pv != r.v {
			fmt.Fprintf(out, "# case %d t %v\n", r.cas, r.t)
			for _, l := range log {
				fmt.Fprintln(out, l)
			}
		}
	}
}
