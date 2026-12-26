package sgp4

import "errors"

// ErrDeepSpace is returned for orbits with periods of 225 minutes or more
// until SDP4 is in place.
var ErrDeepSpace = errors.New("deep space (SDP4) propagation is not implemented yet")

func (s *Satellite) deepInit(epoch, eccsq, xpidot float64) error { return ErrDeepSpace }

func (s *Satellite) dspace(t, tc, em, argpm, inclm, mm, nodem float64) (float64, float64, float64, float64, float64, float64) {
	return em, argpm, inclm, mm, nodem, s.NoUnkozai
}

func (s *Satellite) dpper(t float64, init byte, ep, inclp, nodep, argpp, mp float64) (float64, float64, float64, float64, float64) {
	return ep, inclp, nodep, argpp, mp
}
