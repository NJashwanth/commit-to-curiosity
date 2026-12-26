// Package astro turns SGP4's TEME states into things on and around the
// Earth: Earth-fixed coordinates, latitude, longitude and height, the
// direction an observer has to look, the Sun, and the Earth's shadow.
package astro

import "math"

// Vec is a 3-vector, km or km/s unless said otherwise.
type Vec [3]float64

func (a Vec) Add(b Vec) Vec       { return Vec{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a Vec) Sub(b Vec) Vec       { return Vec{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a Vec) Scale(k float64) Vec { return Vec{a[0] * k, a[1] * k, a[2] * k} }
func (a Vec) Dot(b Vec) float64   { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a Vec) Norm() float64       { return math.Sqrt(a.Dot(a)) }
func (a Vec) Cross(b Vec) Vec {
	return Vec{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}

// angle returns the angle between two vectors, accurately for small and
// large angles alike.
func angle(a, b Vec) float64 {
	return math.Atan2(a.Cross(b).Norm(), a.Dot(b))
}

const (
	// WGS84A is the WGS-84 equatorial radius in km.
	WGS84A = 6378.137
	// WGS84F is the WGS-84 flattening.
	WGS84F = 1 / 298.257223563
	// AU is the astronomical unit in km.
	AU = 149597870.7
	// SunRadius is the solar radius in km.
	SunRadius = 696000.0
	secPerDay = 86400.0
	j2000     = 2451545.0
)

var wgs84E2 = WGS84F * (2 - WGS84F)

// GMST82 returns the 1982 Greenwich mean sidereal time (radians) and its
// rate (radians per second) for a UT1 Julian date split as jd + frac,
// with the day fraction kept apart so the angle keeps its precision.
func GMST82(jd, frac float64) (theta, thetaDot float64) {
	t := (jd - j2000 + frac) / 36525.0
	g := 67310.54841 + (8640184.812866+(0.093104+(-6.2e-6)*t)*t)*t
	dg := 8640184.812866 + (0.093104*2.0+(-6.2e-6*3.0)*t)*t
	f := math.Mod(math.Mod(jd, 1.0)+frac+math.Mod(g/secPerDay, 1.0), 1.0)
	if f < 0 {
		f++
	}
	theta = f * 2 * math.Pi
	thetaDot = (1.0 + dg/(secPerDay*36525.0)) * 2 * math.Pi / secPerDay
	return
}

// TEMEToECEF rotates a TEME state into the Earth-fixed frame (pseudo
// Earth-fixed: polar motion, at most about 15 m at the surface, is left
// out). The time is UT1 as a split Julian date.
func TEMEToECEF(r, v Vec, jdUT1, fracUT1 float64) (Vec, Vec) {
	th, thDot := GMST82(jdUT1, fracUT1)
	c, s := math.Cos(th), math.Sin(th)
	rp := Vec{c*r[0] + s*r[1], -s*r[0] + c*r[1], r[2]}
	vp := Vec{c*v[0] + s*v[1], -s*v[0] + c*v[1], v[2]}
	// subtract omega x r for the rotating frame
	vp[0] += thDot * rp[1]
	vp[1] -= thDot * rp[0]
	return rp, vp
}

// ECEFToTEME is the inverse of TEMEToECEF.
func ECEFToTEME(rp, vp Vec, jdUT1, fracUT1 float64) (Vec, Vec) {
	th, thDot := GMST82(jdUT1, fracUT1)
	vp[0] -= thDot * rp[1]
	vp[1] += thDot * rp[0]
	c, s := math.Cos(th), math.Sin(th)
	r := Vec{c*rp[0] - s*rp[1], s*rp[0] + c*rp[1], rp[2]}
	v := Vec{c*vp[0] - s*vp[1], s*vp[0] + c*vp[1], vp[2]}
	return r, v
}

// Geodetic is a place on or above the WGS-84 ellipsoid: latitude and
// longitude in radians (east positive), height in km.
type Geodetic struct {
	Lat, Lon, Alt float64
}

// Deg makes a Geodetic from degrees and metres.
func Deg(latDeg, lonDeg, altM float64) Geodetic {
	return Geodetic{latDeg * math.Pi / 180, lonDeg * math.Pi / 180, altM / 1000}
}

// ToECEF returns the Earth-fixed position of a geodetic point.
func (g Geodetic) ToECEF() Vec {
	sl, cl := math.Sin(g.Lat), math.Cos(g.Lat)
	n := WGS84A / math.Sqrt(1-wgs84E2*sl*sl)
	return Vec{(n + g.Alt) * cl * math.Cos(g.Lon), (n + g.Alt) * cl * math.Sin(g.Lon), (n*(1-wgs84E2) + g.Alt) * sl}
}

// ECEFToGeodetic finds latitude, longitude and height above the WGS-84
// ellipsoid by iterating on the latitude until it moves less than
// 1e-15 rad (it converges in 3 to 5 steps for anything above the core).
func ECEFToGeodetic(r Vec) Geodetic {
	p := math.Hypot(r[0], r[1])
	lon := math.Atan2(r[1], r[0])
	if p < 1e-9 {
		lat := math.Copysign(math.Pi/2, r[2])
		b := WGS84A * (1 - WGS84F)
		return Geodetic{lat, 0, math.Abs(r[2]) - b}
	}
	lat := math.Atan2(r[2], p*(1-wgs84E2))
	var n float64
	for i := 0; i < 20; i++ {
		sl := math.Sin(lat)
		n = WGS84A / math.Sqrt(1-wgs84E2*sl*sl)
		next := math.Atan2(r[2]+n*wgs84E2*sl, p)
		if math.Abs(next-lat) < 1e-15 {
			lat = next
			break
		}
		lat = next
	}
	sl, cl := math.Sin(lat), math.Cos(lat)
	n = WGS84A / math.Sqrt(1-wgs84E2*sl*sl)
	var alt float64
	if cl > 0.1 {
		alt = p/cl - n
	} else {
		alt = r[2]/sl - n*(1-wgs84E2)
	}
	return Geodetic{lat, lon, alt}
}

// Look is where to point from an observer: azimuth from north through
// east and elevation in radians, range in km and range rate in km/s
// (positive when moving away).
type Look struct {
	Az, El, Range, RangeRate float64
}

// LookAngles computes azimuth, elevation, range and range rate of an
// Earth-fixed state from an observer, through the local south-east-zenith
// frame.
func LookAngles(obs Geodetic, r, v Vec) Look {
	rho := r.Sub(obs.ToECEF())
	sl, cl := math.Sin(obs.Lat), math.Cos(obs.Lat)
	so, co := math.Sin(obs.Lon), math.Cos(obs.Lon)
	south := sl*co*rho[0] + sl*so*rho[1] - cl*rho[2]
	east := -so*rho[0] + co*rho[1]
	zen := cl*co*rho[0] + cl*so*rho[1] + sl*rho[2]
	rng := rho.Norm()
	az := math.Atan2(east, -south)
	if az < 0 {
		az += 2 * math.Pi
	}
	return Look{Az: az, El: math.Asin(zen / rng), Range: rng, RangeRate: rho.Dot(v) / rng}
}

// SunMOD returns the Sun's position in km, in the mean equator and
// equinox of date, from Vallado's low precision series (about 0.01 deg
// over 1950 to 2050). The time is a split Julian date (UT1 or UTC).
func SunMOD(jd, frac float64) Vec {
	const d2r = math.Pi / 180
	t := (jd - j2000 + frac) / 36525.0
	meanLong := math.Mod(280.460+36000.771*t, 360)
	m := math.Mod(357.5291092+35999.05034*t, 360) * d2r
	ecl := (meanLong + 1.914666471*math.Sin(m) + 0.019994643*math.Sin(2*m)) * d2r
	obl := (23.439291 - 0.0130042*t) * d2r
	mag := (1.000140612 - 0.016708617*math.Cos(m) - 0.000139589*math.Cos(2*m)) * AU
	return Vec{mag * math.Cos(ecl), mag * math.Cos(obl) * math.Sin(ecl), mag * math.Sin(obl) * math.Sin(ecl)}
}

// Illumination says how much of the Sun's disc a satellite sees.
type Illumination int

const (
	Sunlit Illumination = iota
	Penumbra
	Umbra
)

func (i Illumination) String() string {
	return [...]string{"sunlit", "penumbra", "umbra"}[i]
}

// Shadow decides whether a satellite at r (km, geocentric) sees the Sun
// at sun (km, same frame) fully, partly or not at all, by comparing the
// angular radii of the Sun and the Earth (a sphere of WGS84A) seen from
// the satellite with the angle between their centres. It also returns
// the visible fraction of the Sun's disc.
func Shadow(r, sun Vec) (Illumination, float64) {
	toSun := sun.Sub(r)
	toEarth := r.Scale(-1)
	a := math.Asin(math.Min(1, SunRadius/toSun.Norm()))
	b := math.Asin(math.Min(1, WGS84A/toEarth.Norm()))
	c := angle(toSun, toEarth)
	switch {
	case c >= a+b:
		return Sunlit, 1
	case c <= b-a:
		return Umbra, 0
	}
	// area of the Sun's disc hidden by the Earth's (two overlapping
	// circles of radii a and b at distance c, small-angle plane geometry)
	x := (c*c + a*a - b*b) / (2 * c)
	y := math.Sqrt(math.Max(0, a*a-x*x))
	hidden := a*a*math.Acos(clamp(x/a)) + b*b*math.Acos(clamp((c-x)/b)) - c*y
	frac := 1 - hidden/(math.Pi*a*a)
	return Penumbra, math.Max(0, math.Min(1, frac))
}

func clamp(x float64) float64 { return math.Max(-1, math.Min(1, x)) }
