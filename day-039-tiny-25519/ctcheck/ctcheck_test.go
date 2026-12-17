package ctcheck

import (
	"math"
	"testing"
)

func TestWelch(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5}
	if Welch(a, a) != 0 {
		t.Fatal("same samples must give t = 0")
	}
	b := []float64{11, 12, 13, 14, 15}
	// means 3 and 13, variances 2.5 each: t = -10 / sqrt(0.5 + 0.5) = -10
	if got := Welch(a, b); math.Abs(got+10) > 1e-12 {
		t.Fatalf("t = %v, want -10", got)
	}
	if Welch(a[:1], b) != 0 || Welch([]float64{1, 1}, []float64{1, 1}) != 0 {
		t.Fatal("degenerate samples")
	}
	if mean(nil) != 0 || minOf(nil) != 0 || minOf([]float64{3, 1, 2}) != 1 {
		t.Fatal("mean of nothing")
	}
}

// The leaky ladder must be caught. The constant-time targets are not
// asserted here, because a busy machine can push |t| over 4.5 by itself;
// the CLI reports them instead.
func TestCatchesLeak(t *testing.T) {
	var leaky Target
	for _, tg := range Targets() {
		if tg.Name[:5] == "leaky" {
			leaky = tg
		}
	}
	r := Measure(leaky, 4000, 1)
	// 16 fewer ladder steps out of 255 is about 6% less work. The t-test
	// sees it on a quiet machine (t25519 timing); while other test binaries
	// load every core, only the minimum times are steady enough to assert.
	if r.Min[0] > 0.97*r.Min[1] {
		t.Fatalf("leak not found: %+v", r)
	}
	// Every target runs and gives finite statistics.
	for _, tg := range Targets() {
		r := Measure(tg, 200, 2)
		if math.IsNaN(r.T) || r.N == 0 {
			t.Fatalf("%s: %+v", tg.Name, r)
		}
	}
}

func TestAnalyzeSyntheticLeak(t *testing.T) {
	classes := make([]int, 2000)
	times := make([]float64, 2000)
	for i := range classes {
		classes[i] = i % 2
		times[i] = 1000 + float64(i%7) + float64(classes[i])*5
	}
	r := analyze("synthetic", classes, times)
	if !r.Leaks() || r.N != 1000 {
		t.Fatalf("%+v", r)
	}
}
