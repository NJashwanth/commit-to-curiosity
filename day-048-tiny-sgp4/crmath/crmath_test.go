package crmath

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type refRow struct {
	fn         string
	args       []float64
	good, libc float64
}

func loadRef(t *testing.T) []refRow {
	f, err := os.Open("../testdata/crmath_ref.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []refRow
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		var r refRow
		r.fn = fs[0]
		var v []float64
		for _, s := range fs[1:] {
			x, err := strconv.ParseFloat(s, 64)
			if err != nil {
				t.Fatal(err)
			}
			v = append(v, x)
		}
		r.args = v[:len(v)-2]
		r.good, r.libc = v[len(v)-2], v[len(v)-1]
		out = append(out, r)
	}
	return out
}

func eval(fn string, a []float64, sin, cos func(float64) float64, atan2, pow func(float64, float64) float64) float64 {
	switch fn {
	case "sin":
		return sin(a[0])
	case "cos":
		return cos(a[0])
	case "atan2":
		return atan2(a[0], a[1])
	}
	return pow(a[0], a[1])
}

// Against 16,000 values computed with mpmath at 200 bits, crmath is
// always correctly rounded, Go's math package is not about a third of
// the time, and glibc misrounds a handful.
func TestCorrectlyRounded(t *testing.T) {
	rows := loadRef(t)
	bad := map[string]int{}
	goBad := map[string]int{}
	libcBad := map[string]int{}
	for _, r := range rows {
		if got := eval(r.fn, r.args, Sin, Cos, Atan2, Pow); got != r.good {
			bad[r.fn]++
			if bad[r.fn] < 4 {
				t.Errorf("%s%v = %v, correctly rounded %v", r.fn, r.args, got, r.good)
			}
		}
		if eval(r.fn, r.args, math.Sin, math.Cos, math.Atan2, math.Pow) != r.good {
			goBad[r.fn]++
		}
		if r.libc != r.good {
			libcBad[r.fn]++
		}
	}
	t.Logf("of %d values: crmath misrounds %v, Go's math %v, glibc %v", len(rows), bad, goBad, libcBad)
	if goBad["sin"] < 500 {
		t.Errorf("expected Go's sin to misround often, got %d", goBad["sin"])
	}
}

func TestSpecialCases(t *testing.T) {
	inf := math.Inf(1)
	nan := math.NaN()
	for _, x := range []float64{0, math.Copysign(0, -1), inf, -inf, nan, 1e300, -2e9} {
		if a, b := Sin(x), math.Sin(x); !(a == b || (math.IsNaN(a) && math.IsNaN(b))) || math.Signbit(a) != math.Signbit(b) {
			t.Errorf("Sin(%v) = %v want %v", x, a, b)
		}
		if a, b := Cos(x), math.Cos(x); !(a == b || (math.IsNaN(a) && math.IsNaN(b))) {
			t.Errorf("Cos(%v) = %v want %v", x, a, b)
		}
	}
	if Sin(1e-10) != 1e-10 || Sin(-3e-9) != -3e-9 {
		t.Error("tiny sine")
	}
	for _, p := range [][2]float64{{0, 1}, {1, 0}, {0, -1}, {-1, 0}, {inf, 1}, {1, inf}, {nan, 1}, {1e-300, 1e300}, {1e300, 1e-300}} {
		a, b := Atan2(p[0], p[1]), math.Atan2(p[0], p[1])
		if !(a == b || (math.IsNaN(a) && math.IsNaN(b))) {
			t.Errorf("Atan2%v = %v want %v", p, a, b)
		}
	}
	if Atan2(1, -1) != 3*math.Pi/4 || Atan2(-1, -1) != -3*math.Pi/4 {
		t.Error("quadrants")
	}
	for _, p := range [][2]float64{{-8, 1.0 / 3}, {0, 2}, {inf, 2}, {2, nan}, {2, inf}, {1, 5}, {5, 0}, {7, 1}, {10, 400}, {10, -400}} {
		a, b := Pow(p[0], p[1]), math.Pow(p[0], p[1])
		if !(a == b || (math.IsNaN(a) && math.IsNaN(b))) {
			t.Errorf("Pow%v = %v want %v", p, a, b)
		}
	}
	if Pow(2, 10) != 1024 || Pow(9, 0.5) != 3 || Pow(10, -3) != 0.001 {
		t.Error("exact powers")
	}
}

// Identities that only hold to the last bit when every result is
// correctly rounded.
func TestExactCases(t *testing.T) {
	if Cos(0) != 1 || Sin(math.Pi) != 1.2246467991473532e-16 || Cos(math.Pi/2) != 6.123233995736766e-17 {
		t.Errorf("pi: %v %v", Sin(math.Pi), Cos(math.Pi/2))
	}
	if Atan2(1, 1) != math.Pi/4 {
		t.Error("atan2(1,1)")
	}
}

func BenchmarkSin(b *testing.B) {
	x := 0.0
	for i := 0; i < b.N; i++ {
		x += Sin(float64(i) * 1e-3)
	}
	_ = x
}

func BenchmarkGoSin(b *testing.B) {
	x := 0.0
	for i := 0; i < b.N; i++ {
		x += math.Sin(float64(i) * 1e-3)
	}
	_ = x
}

func BenchmarkPow(b *testing.B) {
	x := 0.0
	for i := 0; i < b.N; i++ {
		x += Pow(1.01+float64(i%100)*1e-3, 2.0/3)
	}
	_ = x
}
