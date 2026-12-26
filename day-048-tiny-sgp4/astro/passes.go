package astro

import (
	"math"
	"sort"

	"tinysgp4/sgp4"
)

// Observer is a place on the ground and the UT1-UTC offset to use there.
type Observer struct {
	Where Geodetic
	DUT1  float64 // seconds, UT1 - UTC
}

// Sky is what an observer sees of a satellite at one instant.
type Sky struct {
	T       float64 // minutes since the element set epoch
	Look    Look
	Sub     Geodetic // sub-satellite point
	Light   Illumination
	SunEl   float64 // the Sun's elevation at the observer, radians
	TEME    [2]Vec
	ECEF    [2]Vec
	Err     error
	JD, Frc float64 // the instant as a split UTC Julian date
}

// SkyAt propagates sat to tsince minutes and turns the state into what
// the observer sees.
func SkyAt(sat *sgp4.Satellite, obs Observer, tsince float64) Sky {
	s := Sky{T: tsince}
	jd := sat.JDEpoch
	frac := sat.JDEpochF + tsince/1440
	d := math.Floor(frac)
	jd += d
	frac -= d
	s.JD, s.Frc = jd, frac
	r, v, err := sat.Propagate(tsince)
	if err != nil {
		s.Err = err
		return s
	}
	ut1 := frac + obs.DUT1/86400
	re, ve := TEMEToECEF(Vec(r), Vec(v), jd, ut1)
	s.TEME = [2]Vec{Vec(r), Vec(v)}
	s.ECEF = [2]Vec{re, ve}
	s.Look = LookAngles(obs.Where, re, ve)
	s.Sub = ECEFToGeodetic(re)
	sun := SunMOD(jd, frac)
	s.Light, _ = Shadow(Vec(r), sun)
	sunE, _ := TEMEToECEF(sun, Vec{}, jd, ut1)
	s.SunEl = LookAngles(obs.Where, sunE, Vec{}).El
	return s
}

// Pass is one trip of a satellite above an elevation threshold.
type Pass struct {
	Rise, Culmination, Set Sky
	// Visible is true when at some sampled moment the satellite is
	// sunlit while the Sun is at least 6 degrees below the observer's
	// horizon (civil twilight or darker): the conditions for seeing it
	// with the naked eye.
	Visible bool
	// VisibleFrom and VisibleTo bound the visible part (minutes since
	// epoch) and VisibleMinutes is how long of it is visible; all zero
	// when not visible.
	VisibleFrom, VisibleTo, VisibleMinutes float64
}

func elevation(sat *sgp4.Satellite, obs Observer, t float64) float64 {
	s := SkyAt(sat, obs, t)
	if s.Err != nil {
		return math.NaN()
	}
	return s.Look.El
}

// refineMax finds the time of greatest elevation in [a, b] by golden
// section search, to about 0.01 s.
func refineMax(f func(float64) float64, a, b float64) float64 {
	const g = 0.6180339887498949
	c := b - g*(b-a)
	d := a + g*(b-a)
	fc, fd := f(c), f(d)
	for b-a > 1e-4/60 {
		if fc > fd {
			b, d, fd = d, c, fc
			c = b - g*(b-a)
			fc = f(c)
		} else {
			a, c, fc = c, d, fd
			d = a + g*(b-a)
			fd = f(d)
		}
	}
	return (a + b) / 2
}

// bisect finds where f crosses zero between a (f < 0 there if rising)
// and b, to a microsecond.
func bisect(f func(float64) float64, a, b float64) float64 {
	fa := f(a)
	for b-a > 1e-6/60 {
		m := (a + b) / 2
		fm := f(m)
		if (fm >= 0) == (fa >= 0) {
			a, fa = m, fm
		} else {
			b = m
		}
	}
	return (a + b) / 2
}

// FindPasses lists the passes above minEl (radians) between from and to
// (minutes since epoch). It samples the elevation every step minutes,
// refines every local maximum, keeps those above minEl, and then finds
// the rise and set on either side by bisection, so a short grazing pass
// between two samples below the threshold is still found. A step of
// about a hundredth of the orbital period is enough.
func FindPasses(sat *sgp4.Satellite, obs Observer, from, to, step, minEl float64) []Pass {
	f := func(t float64) float64 { return elevation(sat, obs, t) - minEl }
	el := func(t float64) float64 { return elevation(sat, obs, t) }
	var ts, es []float64
	for t := from; t <= to+step/2; t += step {
		ts = append(ts, math.Min(t, to))
		es = append(es, el(math.Min(t, to)))
	}
	var peaks []float64
	for i := range ts {
		if math.IsNaN(es[i]) {
			continue
		}
		left := i == 0 || es[i] >= es[i-1] || math.IsNaN(es[i-1])
		right := i == len(ts)-1 || es[i] > es[i+1] || math.IsNaN(es[i+1])
		if !left || !right {
			continue
		}
		a, b := ts[max(0, i-1)], ts[min(len(ts)-1, i+1)]
		tm := refineMax(el, a, b)
		if el(tm) > minEl {
			peaks = append(peaks, tm)
		}
	}
	var out []Pass
	lastSet := math.Inf(-1)
	for _, tm := range peaks {
		if tm <= lastSet {
			continue
		}
		// walk out from the peak in steps until below the threshold
		rise := from
		for t := tm - step; t > from-step; t -= step {
			if t <= from {
				break
			}
			if f(t) < 0 {
				rise = bisect(f, t, math.Min(t+step, tm))
				break
			}
		}
		set := to
		for t := tm + step; t < to+step; t += step {
			if t >= to {
				break
			}
			if f(t) < 0 {
				set = bisect(f, math.Max(t-step, tm), t)
				break
			}
		}
		lastSet = set
		p := Pass{Rise: SkyAt(sat, obs, rise), Culmination: SkyAt(sat, obs, tm), Set: SkyAt(sat, obs, set)}
		// visibility, sampled every 10 seconds
		for t := rise; t <= set; t += 10.0 / 60 {
			s := SkyAt(sat, obs, t)
			if s.Err == nil && s.Light == Sunlit && s.SunEl < -6*math.Pi/180 {
				if !p.Visible {
					p.Visible, p.VisibleFrom = true, t
				}
				p.VisibleTo = t
				p.VisibleMinutes += 10.0 / 60
			}
		}
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Rise.T < out[j].Rise.T })
	return out
}
