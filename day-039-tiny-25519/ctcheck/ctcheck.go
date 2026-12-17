// Package ctcheck is a small dudect-style timing test (Reparaz, Balasch
// and Verbauwhede, 2017). It times a function on inputs from two classes,
// usually one fixed secret against random secrets, in random order, and
// asks with Welch's t-test whether the two timing distributions differ.
// |t| above 4.5 is the usual line for "this leaks". A small |t| is not a
// proof of constant time, only a failure to find a difference.
package ctcheck

import (
	"math"
	"math/rand/v2"
	"runtime"
	"runtime/debug"
	"sort"
	"time"
)

// Target is something to time. Prepare builds the input for one
// measurement of the given class (0 or 1) outside the timed region; Run is
// the timed call.
type Target struct {
	Name    string
	Prepare func(class int, r *rand.Rand) any
	Run     func(input any)
}

// Result holds the statistics for one target.
type Result struct {
	Name     string
	N        int        // measurements kept per class, before cropping
	Mean     [2]float64 // mean time per class, in nanoseconds
	Min      [2]float64 // fastest time per class, which noise cannot lower
	T        float64    // Welch t on all measurements
	TCropped float64    // Welch t on measurements below the 90th percentile
	MaxAbsT  float64    // the larger |t| of the two
}

// Leaks reports whether the result crosses the usual |t| > 4.5 line.
func (r Result) Leaks() bool { return r.MaxAbsT > 4.5 }

// Measure times n calls of t, about half per class, in random order.
func Measure(t Target, n int, seed uint64) Result {
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	classes := make([]int, n)
	inputs := make([]any, n)
	for i := range classes {
		classes[i] = r.IntN(2)
		inputs[i] = t.Prepare(classes[i], r)
	}
	// Warm up caches and the branch predictor.
	for i := 0; i < 50 && i < n; i++ {
		t.Run(inputs[i])
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	old := debug.SetGCPercent(-1)
	defer debug.SetGCPercent(old)

	times := make([]float64, n)
	for i := range inputs {
		start := time.Now()
		t.Run(inputs[i])
		times[i] = float64(time.Since(start).Nanoseconds())
	}
	return analyze(t.Name, classes, times)
}

func analyze(name string, classes []int, times []float64) Result {
	res := Result{Name: name}
	var a, b []float64
	for i, c := range classes {
		if c == 0 {
			a = append(a, times[i])
		} else {
			b = append(b, times[i])
		}
	}
	res.N = min(len(a), len(b))
	res.Mean[0], res.Mean[1] = mean(a), mean(b)
	res.Min[0], res.Min[1] = minOf(a), minOf(b)
	res.T = Welch(a, b)
	all := append([]float64{}, times...)
	sort.Float64s(all)
	cut := all[len(all)*9/10]
	res.TCropped = Welch(below(a, cut), below(b, cut))
	res.MaxAbsT = math.Max(math.Abs(res.T), math.Abs(res.TCropped))
	return res
}

func below(x []float64, cut float64) []float64 {
	var out []float64
	for _, v := range x {
		if v <= cut {
			out = append(out, v)
		}
	}
	return out
}

func minOf(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	m := x[0]
	for _, v := range x {
		m = math.Min(m, v)
	}
	return m
}

func mean(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	s := 0.0
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

// Welch returns Welch's t statistic for the difference of two means.
// It returns 0 when either sample has fewer than two values.
func Welch(a, b []float64) float64 {
	if len(a) < 2 || len(b) < 2 {
		return 0
	}
	ma, mb := mean(a), mean(b)
	va, vb := 0.0, 0.0
	for _, v := range a {
		va += (v - ma) * (v - ma)
	}
	for _, v := range b {
		vb += (v - mb) * (v - mb)
	}
	va /= float64(len(a) - 1)
	vb /= float64(len(b) - 1)
	den := math.Sqrt(va/float64(len(a)) + vb/float64(len(b)))
	if den == 0 {
		return 0
	}
	return (ma - mb) / den
}
