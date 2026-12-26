// Command catstudy propagates a catalog of element sets with tiny-sgp4
// and compares every state with the reference C++ states written by
// scripts/ref_catalog.py: how many are bit for bit equal, how far apart
// the others are, whether the error codes agree, all per orbit class and
// with both of the elementary function libraries, and how fast it runs.
//
//	python scripts/make_catalog.py 20000 > /tmp/catalog.tle
//	python scripts/ref_catalog.py /tmp/catalog.tle /tmp/catalog.ref
//	go run ./cmd/catstudy /tmp/catalog.tle /tmp/catalog.ref
package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"time"

	"tinysgp4/sgp4"
)

// times must match TIMES in scripts/ref_catalog.py
var times = []float64{-1440, 0, 90, 1440, 4320, 10080, 43200, 525960, 3652500}

type stats struct {
	states, same, errAgree, errDiffer int
	worst                             float64
	worstWhat                         string
	hist                              [8]int // differences by decade: <1e-15 .. >=1e-8 km
}

func main() { os.Exit(run(os.Args[1:], os.Stdout)) }

func run(args []string, out io.Writer) int {
	if len(args) != 2 {
		fmt.Fprintln(out, "usage: catstudy catalog.tle catalog.ref")
		return 2
	}
	text, err := os.ReadFile(args[0])
	if err != nil {
		fmt.Fprintln(out, err)
		return 1
	}
	tles, err := sgp4.ParseTLEs(string(text))
	if err != nil {
		fmt.Fprintln(out, err)
		return 1
	}
	raw, err := os.ReadFile(args[1])
	if err != nil {
		fmt.Fprintln(out, err)
		return 1
	}
	rec := len(times) * 7
	if len(raw) != len(tles)*rec*8 {
		fmt.Fprintf(out, "%s holds %d values, want %d\n", args[1], len(raw)/8, len(tles)*rec)
		return 1
	}
	ref := make([]float64, len(raw)/8)
	for i := range ref {
		ref[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[8*i:]))
	}
	fmt.Fprintf(out, "%d element sets, %d instants each (minutes from epoch: %v)\n\n", len(tles), len(times), times)
	for _, m := range []sgp4.MathLib{sgp4.GoMath, sgp4.CorrectlyRounded} {
		sgp4.UseMath(m)
		byClass := map[string]*stats{}
		all := &stats{}
		decayed := &stats{}
		runaway := &stats{}
		for i, t := range tles {
			st := byClass[t.Name]
			if st == nil {
				st = &stats{}
				byClass[t.Name] = st
			}
			sat, initErr := sgp4.NewSatellite(t, sgp4.WGS72, 'i')
			for k, ts := range times {
				base := (i*len(times) + k) * 7
				code := int(ref[base])
				var r, v [3]float64
				err := initErr
				if sat != nil {
					r, v, err = sat.Propagate(ts)
				}
				got := sgp4.ErrorCode(err)
				for _, s := range []*stats{st, all} {
					if got != code {
						s.errDiffer++
					} else if code != 0 {
						s.errAgree++
					}
				}
				if got != code || (code != 0 && code != 6) {
					continue
				}
				d := 0.0
				for j := 0; j < 3; j++ {
					d = math.Max(d, math.Abs(r[j]-ref[base+1+j]))
					d = math.Max(d, math.Abs(v[j]-ref[base+4+j]))
				}
				group := []*stats{st, all}
				rr := math.Sqrt(ref[base+1]*ref[base+1] + ref[base+2]*ref[base+2] + ref[base+3]*ref[base+3])
				if code == 6 {
					// decayed: the reference still returns the vectors, which
					// come from a solution that no longer means anything
					group = []*stats{decayed}
				} else if rr > 1e6 {
					// runaway: the drag polynomial tempa = 1 - C1 t - D2 t^2 ...
					// has passed through zero, and a = a0 tempa^2 grows again
					// without any error code; compare these relative to |r|
					group = []*stats{runaway}
					d /= rr
				}
				for _, s := range group {
					s.states++
					if d == 0 {
						s.same++
					}
					b := 0
					if d > 0 {
						b = int(math.Floor(math.Log10(d))) + 16
						b = max(1, min(7, b))
					}
					s.hist[b]++
					if d > s.worst {
						s.worst = d
						s.worstWhat = fmt.Sprintf("%s at %g min", t.SatNum, ts)
					}
				}
			}
		}
		fmt.Fprintf(out, "%s:\n", m)
		fmt.Fprintf(out, "  %-14s %8s %14s %12s  %s\n", "class", "states", "bit for bit", "worst km", "error codes")
		names := make([]string, 0, len(byClass))
		for n := range byClass {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range append(names, "all") {
			s := byClass[n]
			if n == "all" {
				s = all
			}
			fmt.Fprintf(out, "  %-14s %8d %7d %5.1f%% %12.2e  %d agree, %d differ\n", n, s.states, s.same,
				100*float64(s.same)/float64(max(1, s.states)), s.worst, s.errAgree, s.errDiffer)
		}
		fmt.Fprintf(out, "  worst: %s\n", all.worstWhat)
		fmt.Fprintf(out, "  runaway states (|r| over 1e6 km with no error code): %d, %d bit for bit, worst relative difference %.2e (%s)\n",
			runaway.states, runaway.same, runaway.worst, runaway.worstWhat)
		fmt.Fprintf(out, "  decayed states (error 6, vectors still returned): %d, %d bit for bit, worst %.2e km (%s)\n",
			decayed.states, decayed.same, decayed.worst, decayed.worstWhat)
		fmt.Fprintf(out, "  differences (km): equal %d, <1e-14 %d, <1e-13 %d, <1e-12 %d, <1e-11 %d, <1e-10 %d, <1e-9 %d, more %d\n\n",
			all.hist[0], all.hist[1], all.hist[2], all.hist[3], all.hist[4], all.hist[5], all.hist[6], all.hist[7])
	}
	sgp4.UseMath(sgp4.GoMath)
	speed(out, tles)
	return 0
}

// speed times the same propagations as the C++ timing in
// scripts/ref_catalog.py: near-earth satellites with 2026 epochs at 20
// instants in 2026.
func speed(out io.Writer, tles []*sgp4.TLE) {
	var near []*sgp4.Satellite
	for _, t := range tles {
		s, err := sgp4.NewSatellite(t, sgp4.WGS72, 'i')
		if _ = err; s != nil && s.JDEpoch > 2461040 && !s.IsDeepSpace() {
			near = append(near, s)
		}
	}
	if len(near) == 0 {
		return
	}
	for _, m := range []sgp4.MathLib{sgp4.GoMath, sgp4.CorrectlyRounded} {
		sgp4.UseMath(m)
		best := math.Inf(1)
		for rep := 0; rep < 5; rep++ {
			start := time.Now()
			for k := 0; k < 20; k++ {
				jd := 2461041.5 + float64(k)*18.25
				for _, s := range near {
					s.PropagateJD(jd, 0)
				}
			}
			best = math.Min(best, float64(time.Since(start).Nanoseconds())/float64(20*len(near)))
		}
		fmt.Fprintf(out, "speed with %s: %d near-earth satellites x 20 instants, %.0f ns per propagation\n", m, len(near), best)
	}
	sgp4.UseMath(sgp4.GoMath)
}
