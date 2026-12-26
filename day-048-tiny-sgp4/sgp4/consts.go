// Package sgp4 implements the SGP4 and SDP4 analytical orbit propagators
// for NORAD two-line element sets, following David Vallado's 2006 revision
// ("Revisiting Spacetrack Report #3", AIAA 2006-6753) statement for
// statement, so that results agree with the reference C++ code.
package sgp4

import "math"

// Gravity holds one of the three Earth models SGP4 can run with.
// Element sets are fitted with WGS-72, so that is the right choice for
// real TLEs; the others exist for experiments.
type Gravity struct {
	Name          string
	TuMin         float64 // minutes in one time unit
	Mu            float64 // km^3/s^2
	RadiusEarthKm float64 // km
	Xke           float64 // sqrt(GM) in earth radii^1.5 per minute
	J2, J3, J4    float64
	J3oJ2         float64
}

// WGS72Old is the model in the 1980 Spacetrack report, with xke given as
// a rounded literal.
var WGS72Old = func() Gravity {
	g := Gravity{Name: "wgs72old", Mu: 398600.79964, RadiusEarthKm: 6378.135, Xke: 0.0743669161,
		J2: 0.001082616, J3: -0.00000253881, J4: -0.00000165597}
	g.TuMin = 1.0 / g.Xke
	g.J3oJ2 = g.J3 / g.J2
	return g
}()

// WGS72 is the model element sets are generated with.
var WGS72 = func() Gravity {
	g := Gravity{Name: "wgs72", Mu: 398600.8, RadiusEarthKm: 6378.135,
		J2: 0.001082616, J3: -0.00000253881, J4: -0.00000165597}
	r := g.RadiusEarthKm
	g.Xke = 60.0 / math.Sqrt(r*r*r/g.Mu)
	g.TuMin = 1.0 / g.Xke
	g.J3oJ2 = g.J3 / g.J2
	return g
}()

// WGS84 uses the newer constants. It is not what TLEs are fitted with.
var WGS84 = func() Gravity {
	g := Gravity{Name: "wgs84", Mu: 398600.5, RadiusEarthKm: 6378.137,
		J2: 0.00108262998905, J3: -0.00000253215306, J4: -0.00000161098761}
	r := g.RadiusEarthKm
	g.Xke = 60.0 / math.Sqrt(r*r*r/g.Mu)
	g.TuMin = 1.0 / g.Xke
	g.J3oJ2 = g.J3 / g.J2
	return g
}()

// GravityByName returns a model by its name, or false.
func GravityByName(name string) (Gravity, bool) {
	switch name {
	case "wgs72old":
		return WGS72Old, true
	case "wgs72":
		return WGS72, true
	case "wgs84":
		return WGS84, true
	}
	return Gravity{}, false
}

const (
	twoPi   = 2.0 * math.Pi
	deg2rad = math.Pi / 180.0
	// minutes per day over 2 pi: converts rev/day to rad/min
	xpdotp = 1440.0 / (2.0 * math.Pi)
)
