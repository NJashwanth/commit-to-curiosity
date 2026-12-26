package sgp4

import (
	"errors"
	"fmt"
	"math"
)

// Satellite is an initialised propagator: the element set plus every
// coefficient sgp4init derives from it (Vallado's elsetrec).
type Satellite struct {
	SatNum   string
	Grav     Gravity
	OpsMode  byte // 'i' improved (the default) or 'a' AFSPC compatibility
	JDEpoch  float64
	JDEpochF float64
	Epoch    float64 // days since 1949 December 31 0h UT

	// mean elements at epoch, radians and radians per minute
	BStar, NDot, NDDot, Ecco, ArgPo, Inclo, Mo, NoKozai, NodeO float64
	NoUnkozai                                                  float64
	A, AltA, AltP                                              float64

	// near earth
	isimp                                       int
	method                                      byte // 'n' near earth, 'd' deep space
	aycof, con41, cc1, cc4, cc5, d2, d3, d4     float64
	delmo, eta, argpdot, omgcof, sinmao, t      float64
	t2cof, t3cof, t4cof, t5cof, x1mth2          float64
	x7thm1, mdot, nodedot, xlcof, xmcof, nodecf float64

	// deep space
	irez                                                      int
	d2201, d2211, d3210, d3222, d4410, d4422, d5220, d5232    float64
	d5421, d5433, dedt, del1, del2, del3, didt, dmdt, dnodt   float64
	domdt, e3, ee2, peo, pgho, pho, pinco, plo, se2, se3      float64
	sgh2, sgh3, sgh4, sh2, sh3, si2, si3, sl2, sl3, sl4, gsto float64
	xfact, xgh2, xgh3, xgh4, xh2, xh3, xi2, xi3, xl2, xl3     float64
	xl4, xlamo, zmol, zmos, atime, xli, xni                   float64

	init byte

	// osculating-ish mean elements of the last propagation
	Am, Em, Im, Om, Argpm, Mm, Nm float64
}

// Error is an SGP4 propagation failure, with Vallado's error code.
type Error struct {
	Code int
	Msg  string
}

func (e *Error) Error() string { return fmt.Sprintf("sgp4 error %d: %s", e.Code, e.Msg) }

var errMessages = map[int]string{
	1: "mean eccentricity is outside 0 <= e < 1",
	2: "mean motion has fallen below zero",
	3: "perturbed eccentricity is outside 0 <= e <= 1",
	4: "semi-latus rectum is below zero",
	6: "the orbit has decayed",
}

func sgpErr(code int) *Error { return &Error{Code: code, Msg: errMessages[code]} }

// ErrorCode returns the SGP4 error code in err, or 0.
func ErrorCode(err error) int {
	var e *Error
	if errors.As(err, &e) {
		return e.Code
	}
	return 0
}

// IsDeepSpace reports whether the satellite is propagated with SDP4
// (orbital period of 225 minutes or more).
func (s *Satellite) IsDeepSpace() bool { return s.method == 'd' }

// Resonance returns 0 for none, 1 for one-day (geosynchronous) and 2 for
// half-day (Molniya-like) resonance.
func (s *Satellite) Resonance() int { return s.irez }

// SimplifiedDrag reports whether the drag terms of degree 3 and above are
// dropped (perigee under 220 km, or deep space).
func (s *Satellite) SimplifiedDrag() bool { return s.isimp == 1 }

// NewSatellite initialises a propagator from an element set, exactly as
// twoline2rv followed by sgp4init does.
func NewSatellite(t *TLE, grav Gravity, opsmode byte) (*Satellite, error) {
	jd, jdf := t.Epoch()
	// The TLE prints its epoch to 1e-8 days; days2mdhms and jday leave
	// float noise below that, which python sgp4's wrapper rounds away
	// before computing minutes since epoch. The initialisation itself uses
	// the unrounded value, as twoline2rv does.
	s := &Satellite{JDEpoch: jd, JDEpochF: math.Round(jdf*1e8) / 1e8}
	err := s.init4(grav, opsmode, t.SatNum, (jd+jdf)-2433281.5,
		t.BStar, t.NDot/(xpdotp*1440.0), t.NDDot/(xpdotp*1440.0*1440),
		t.Ecc, t.ArgP*deg2rad, t.Incl*deg2rad, t.MeanAnomaly*deg2rad,
		t.MeanMotion/xpdotp, t.RAAN*deg2rad)
	return s, err
}

// NewSatelliteFromElements initialises a propagator from mean elements in
// SGP4's own units (radians, radians per minute, epoch in days since
// 1949 December 31 0h).
func NewSatelliteFromElements(grav Gravity, opsmode byte, satnum string, epoch,
	bstar, ndot, nddot, ecco, argpo, inclo, mo, noKozai, nodeo float64) (*Satellite, error) {
	s := &Satellite{}
	whole := math.Floor(epoch)
	s.JDEpoch = whole + 2433281.5
	s.JDEpochF = epoch - whole
	err := s.init4(grav, opsmode, satnum, epoch, bstar, ndot, nddot, ecco, argpo, inclo, mo, noKozai, nodeo)
	return s, err
}

func (s *Satellite) init4(grav Gravity, opsmode byte, satn string, epoch,
	xbstar, xndot, xnddot, xecco, xargpo, xinclo, xmo, xnoKozai, xnodeo float64) error {
	const temp4 = 1.5e-12
	jd, jdf := s.JDEpoch, s.JDEpochF
	*s = Satellite{JDEpoch: jd, JDEpochF: jdf}
	s.method = 'n'
	s.Grav = grav
	s.OpsMode = opsmode
	s.SatNum = satn
	s.Epoch = epoch
	s.BStar = xbstar
	s.NDot = xndot
	s.NDDot = xnddot
	s.Ecco = xecco
	s.ArgPo = xargpo
	s.Inclo = xinclo
	s.Mo = xmo
	s.NoKozai = xnoKozai
	s.NodeO = xnodeo

	re := grav.RadiusEarthKm
	ss := 78.0/re + 1.0
	qzms2ttemp := (120.0 - 78.0) / re
	qzms2t := qzms2ttemp * qzms2ttemp * qzms2ttemp * qzms2ttemp
	x2o3 := 2.0 / 3.0

	s.init = 'y'
	s.t = 0.0

	in := s.initl(epoch)
	ao, cosio, cosio2, eccsq, omeosq, posq, rp, rteosq, sinio, con42 :=
		in.ao, in.cosio, in.cosio2, in.eccsq, in.omeosq, in.posq, in.rp, in.rteosq, in.sinio, in.con42

	s.A = mPow(s.NoUnkozai*grav.TuMin, -2.0/3.0)
	s.AltA = s.A*(1.0+s.Ecco) - 1.0
	s.AltP = s.A*(1.0-s.Ecco) - 1.0

	if omeosq >= 0.0 || s.NoUnkozai >= 0.0 {
		s.isimp = 0
		if rp < 220.0/re+1.0 {
			s.isimp = 1
		}
		sfour := ss
		qzms24 := qzms2t
		perige := (rp - 1.0) * re

		// for perigees below 156 km, s and qoms2t are altered
		if perige < 156.0 {
			sfour = perige - 78.0
			if perige < 98.0 {
				sfour = 20.0
			}
			qzms24temp := (120.0 - sfour) / re
			qzms24 = qzms24temp * qzms24temp * qzms24temp * qzms24temp
			sfour = sfour/re + 1.0
		}
		pinvsq := 1.0 / posq

		tsi := 1.0 / (ao - sfour)
		s.eta = ao * s.Ecco * tsi
		etasq := s.eta * s.eta
		eeta := s.Ecco * s.eta
		psisq := math.Abs(1.0 - etasq)
		coef := qzms24 * mPow(tsi, 4.0)
		coef1 := coef / mPow(psisq, 3.5)
		cc2 := coef1 * s.NoUnkozai * (ao*(1.0+1.5*etasq+eeta*
			(4.0+etasq)) + 0.375*grav.J2*tsi/psisq*s.con41*
			(8.0+3.0*etasq*(8.0+etasq)))
		s.cc1 = s.BStar * cc2
		cc3 := 0.0
		if s.Ecco > 1.0e-4 {
			cc3 = -2.0 * coef * tsi * grav.J3oJ2 * s.NoUnkozai * sinio / s.Ecco
		}
		s.x1mth2 = 1.0 - cosio2
		s.cc4 = 2.0 * s.NoUnkozai * coef1 * ao * omeosq *
			(s.eta*(2.0+0.5*etasq) + s.Ecco*
				(0.5+2.0*etasq) - grav.J2*tsi/(ao*psisq)*
				(-3.0*s.con41*(1.0-2.0*eeta+etasq*
					(1.5-0.5*eeta))+0.75*s.x1mth2*
					(2.0*etasq-eeta*(1.0+etasq))*mCos(2.0*s.ArgPo)))
		s.cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75*
			(etasq+eeta) + eeta*etasq)
		cosio4 := cosio2 * cosio2
		temp1 := 1.5 * grav.J2 * pinvsq * s.NoUnkozai
		temp2 := 0.5 * temp1 * grav.J2 * pinvsq
		temp3 := -0.46875 * grav.J4 * pinvsq * pinvsq * s.NoUnkozai
		s.mdot = s.NoUnkozai + 0.5*temp1*rteosq*s.con41 + 0.0625*
			temp2*rteosq*(13.0-78.0*cosio2+137.0*cosio4)
		s.argpdot = -0.5*temp1*con42 + 0.0625*temp2*
			(7.0-114.0*cosio2+395.0*cosio4) +
			temp3*(3.0-36.0*cosio2+49.0*cosio4)
		xhdot1 := -temp1 * cosio
		s.nodedot = xhdot1 + (0.5*temp2*(4.0-19.0*cosio2)+
			2.0*temp3*(3.0-7.0*cosio2))*cosio
		xpidot := s.argpdot + s.nodedot
		s.omgcof = s.BStar * cc3 * mCos(s.ArgPo)
		s.xmcof = 0.0
		if s.Ecco > 1.0e-4 {
			s.xmcof = -x2o3 * coef * s.BStar / eeta
		}
		s.nodecf = 3.5 * omeosq * xhdot1 * s.cc1
		s.t2cof = 1.5 * s.cc1
		// sgp4fix for divide by zero with xinco = 180 deg
		if math.Abs(cosio+1.0) > 1.5e-12 {
			s.xlcof = -0.25 * grav.J3oJ2 * sinio * (3.0 + 5.0*cosio) / (1.0 + cosio)
		} else {
			s.xlcof = -0.25 * grav.J3oJ2 * sinio * (3.0 + 5.0*cosio) / temp4
		}
		s.aycof = -0.5 * grav.J3oJ2 * sinio
		delmotemp := 1.0 + s.eta*mCos(s.Mo)
		s.delmo = delmotemp * delmotemp * delmotemp
		s.sinmao = mSin(s.Mo)
		s.x7thm1 = 7.0*cosio2 - 1.0

		// deep space initialisation
		if 2*math.Pi/s.NoUnkozai >= 225.0 {
			s.method = 'd'
			s.isimp = 1
			if err := s.deepInit(epoch, eccsq, xpidot); err != nil {
				return err
			}
		}

		// drag terms of degree 3 and up
		if s.isimp != 1 {
			cc1sq := s.cc1 * s.cc1
			s.d2 = 4.0 * ao * tsi * cc1sq
			temp := s.d2 * tsi * s.cc1 / 3.0
			s.d3 = (17.0*ao + sfour) * temp
			s.d4 = 0.5 * temp * ao * tsi * (221.0*ao + 31.0*sfour) *
				s.cc1
			s.t3cof = s.d2 + 2.0*cc1sq
			s.t4cof = 0.25 * (3.0*s.d3 + s.cc1*
				(12.0*s.d2+10.0*cc1sq))
			s.t5cof = 0.2 * (3.0*s.d4 +
				12.0*s.cc1*s.d3 +
				6.0*s.d2*s.d2 +
				15.0*cc1sq*(2.0*s.d2+cc1sq))
		}
	}
	// the reference code propagates to epoch once, ignoring the result
	// apart from the error code it leaves behind
	_, _, err := s.Propagate(0.0)
	s.init = 'n'
	return err
}

type initlOut struct {
	ainv, ao, con42, cosio, cosio2, eccsq, omeosq, posq, rp, rteosq, sinio float64
}

// initl recovers the original (un-Kozai'd) mean motion and semi-major
// axis and sets the sidereal time at epoch.
func (s *Satellite) initl(epoch float64) initlOut {
	var o initlOut
	x2o3 := 2.0 / 3.0
	g := s.Grav
	o.eccsq = s.Ecco * s.Ecco
	o.omeosq = 1.0 - o.eccsq
	o.rteosq = math.Sqrt(o.omeosq)
	o.cosio = mCos(s.Inclo)
	o.cosio2 = o.cosio * o.cosio

	ak := mPow(g.Xke/s.NoKozai, x2o3)
	d1 := 0.75 * g.J2 * (3.0*o.cosio2 - 1.0) / (o.rteosq * o.omeosq)
	del := d1 / (ak * ak)
	adel := ak * (1.0 - del*del - del*
		(1.0/3.0+134.0*del*del/81.0))
	del = d1 / (adel * adel)
	s.NoUnkozai = s.NoKozai / (1.0 + del)

	o.ao = mPow(g.Xke/s.NoUnkozai, x2o3)
	o.sinio = mSin(s.Inclo)
	po := o.ao * o.omeosq
	o.con42 = 1.0 - 5.0*o.cosio2
	s.con41 = -o.con42 - o.cosio2 - o.cosio2
	o.ainv = 1.0 / o.ao
	o.posq = po * po
	o.rp = o.ao * (1.0 - s.Ecco)
	s.method = 'n'
	// the reference code also computes the 1970-based sidereal time of
	// the AFSPC version but then always uses gstime
	s.gsto = GSTime(epoch + 2433281.5)
	return o
}

// Propagate returns position (km) and velocity (km/s) in the TEME frame
// at tsince minutes from epoch.
func (s *Satellite) Propagate(tsince float64) (r, v [3]float64, err error) {
	const temp4 = 1.5e-12
	g := s.Grav
	x2o3 := 2.0 / 3.0
	vkmpersec := g.RadiusEarthKm * g.Xke / 60.0

	s.t = tsince

	// secular gravity and atmospheric drag
	xmdf := s.Mo + s.mdot*s.t
	argpdf := s.ArgPo + s.argpdot*s.t
	nodedf := s.NodeO + s.nodedot*s.t
	argpm := argpdf
	mm := xmdf
	t2 := s.t * s.t
	nodem := nodedf + s.nodecf*t2
	tempa := 1.0 - s.cc1*s.t
	tempe := s.BStar * s.cc4 * s.t
	templ := s.t2cof * t2

	if s.isimp != 1 {
		delomg := s.omgcof * s.t
		delmtemp := 1.0 + s.eta*mCos(xmdf)
		delm := s.xmcof *
			(delmtemp*delmtemp*delmtemp -
				s.delmo)
		temp := delomg + delm
		mm = xmdf + temp
		argpm = argpdf - temp
		t3 := t2 * s.t
		t4 := t3 * s.t
		tempa = tempa - s.d2*t2 - s.d3*t3 -
			s.d4*t4
		tempe = tempe + s.BStar*s.cc5*(mSin(mm)-
			s.sinmao)
		templ = templ + s.t3cof*t3 + t4*(s.t4cof+
			s.t*s.t5cof)
	}

	nm := s.NoUnkozai
	em := s.Ecco
	inclm := s.Inclo
	if s.method == 'd' {
		tc := s.t
		em, argpm, inclm, mm, nodem, nm = s.dspace(s.t, tc, em, argpm, inclm, mm, nodem)
	}

	if nm <= 0.0 {
		return r, v, sgpErr(2)
	}
	am := mPow(g.Xke/nm, x2o3) * tempa * tempa
	nm = g.Xke / mPow(am, 1.5)
	em = em - tempe

	// fix tolerance for error recognition
	if em >= 1.0 || em < -0.001 {
		return r, v, sgpErr(1)
	}
	// avoid a divide by zero
	if em < 1.0e-6 {
		em = 1.0e-6
	}
	mm = mm + s.NoUnkozai*templ
	xlm := mm + argpm + nodem

	nodem = math.Mod(nodem, twoPi)
	argpm = math.Mod(argpm, twoPi)
	xlm = math.Mod(xlm, twoPi)
	mm = math.Mod(xlm-argpm-nodem, twoPi)

	s.Am, s.Em, s.Im, s.Om, s.Argpm, s.Mm, s.Nm = am, em, inclm, nodem, argpm, mm, nm

	// lunar-solar periodics
	sinim := mSin(inclm)
	cosim := mCos(inclm)
	ep := em
	xincp := inclm
	argpp := argpm
	nodep := nodem
	mp := mm
	sinip := sinim
	cosip := cosim
	if s.method == 'd' {
		ep, xincp, nodep, argpp, mp = s.dpper(s.t, 'n', ep, xincp, nodep, argpp, mp)
		if xincp < 0.0 {
			xincp = -xincp
			nodep = nodep + math.Pi
			argpp = argpp - math.Pi
		}
		if ep < 0.0 || ep > 1.0 {
			return r, v, sgpErr(3)
		}
	}

	// long period periodics
	if s.method == 'd' {
		sinip = mSin(xincp)
		cosip = mCos(xincp)
		s.aycof = -0.5 * g.J3oJ2 * sinip
		if math.Abs(cosip+1.0) > 1.5e-12 {
			s.xlcof = -0.25 * g.J3oJ2 * sinip * (3.0 + 5.0*cosip) / (1.0 + cosip)
		} else {
			s.xlcof = -0.25 * g.J3oJ2 * sinip * (3.0 + 5.0*cosip) / temp4
		}
	}
	axnl := ep * mCos(argpp)
	temp := 1.0 / (am * (1.0 - ep*ep))
	aynl := ep*mSin(argpp) + temp*s.aycof
	xl := mp + argpp + nodep + temp*s.xlcof*axnl

	// solve Kepler's equation
	u := math.Mod(xl-nodep, twoPi)
	eo1 := u
	tem5 := 9999.9
	var sineo1, coseo1 float64
	for ktr := 1; math.Abs(tem5) >= 1.0e-12 && ktr <= 10; ktr++ {
		sineo1 = mSin(eo1)
		coseo1 = mCos(eo1)
		tem5 = 1.0 - coseo1*axnl - sineo1*aynl
		tem5 = (u - aynl*coseo1 + axnl*sineo1 - eo1) / tem5
		if math.Abs(tem5) >= 0.95 {
			if tem5 > 0.0 {
				tem5 = 0.95
			} else {
				tem5 = -0.95
			}
		}
		eo1 = eo1 + tem5
	}

	// short period preliminary quantities
	ecose := axnl*coseo1 + aynl*sineo1
	esine := axnl*sineo1 - aynl*coseo1
	el2 := axnl*axnl + aynl*aynl
	pl := am * (1.0 - el2)
	if pl < 0.0 {
		return r, v, sgpErr(4)
	}
	rl := am * (1.0 - ecose)
	rdotl := math.Sqrt(am) * esine / rl
	rvdotl := math.Sqrt(pl) / rl
	betal := math.Sqrt(1.0 - el2)
	temp = esine / (1.0 + betal)
	sinu := am / rl * (sineo1 - aynl - axnl*temp)
	cosu := am / rl * (coseo1 - axnl + aynl*temp)
	su := mAtan2(sinu, cosu)
	sin2u := (cosu + cosu) * sinu
	cos2u := 1.0 - 2.0*sinu*sinu
	temp = 1.0 / pl
	temp1 := 0.5 * g.J2 * temp
	temp2 := temp1 * temp

	// update for short period periodics
	if s.method == 'd' {
		cosisq := cosip * cosip
		s.con41 = 3.0*cosisq - 1.0
		s.x1mth2 = 1.0 - cosisq
		s.x7thm1 = 7.0*cosisq - 1.0
	}
	mrt := rl*(1.0-1.5*temp2*betal*s.con41) +
		0.5*temp1*s.x1mth2*cos2u
	su = su - 0.25*temp2*s.x7thm1*sin2u
	xnode := nodep + 1.5*temp2*cosip*sin2u
	xinc := xincp + 1.5*temp2*cosip*sinip*cos2u
	mvt := rdotl - nm*temp1*s.x1mth2*sin2u/g.Xke
	rvdot := rvdotl + nm*temp1*(s.x1mth2*cos2u+
		1.5*s.con41)/g.Xke

	// orientation vectors
	sinsu := mSin(su)
	cossu := mCos(su)
	snod := mSin(xnode)
	cnod := mCos(xnode)
	sini := mSin(xinc)
	cosi := mCos(xinc)
	xmx := -snod * cosi
	xmy := cnod * cosi
	ux := xmx*sinsu + cnod*cossu
	uy := xmy*sinsu + snod*cossu
	uz := sini * sinsu
	vx := xmx*cossu - cnod*sinsu
	vy := xmy*cossu - snod*sinsu
	vz := sini * cossu

	r[0] = (mrt * ux) * g.RadiusEarthKm
	r[1] = (mrt * uy) * g.RadiusEarthKm
	r[2] = (mrt * uz) * g.RadiusEarthKm
	v[0] = (mvt*ux + rvdot*vx) * vkmpersec
	v[1] = (mvt*uy + rvdot*vy) * vkmpersec
	v[2] = (mvt*uz + rvdot*vz) * vkmpersec

	// the reference code returns the vectors along with this error
	if mrt < 1.0 {
		return r, v, sgpErr(6)
	}
	return r, v, nil
}

// PropagateJD propagates to a split Julian date, computing minutes since
// epoch as the reference wrapper does.
func (s *Satellite) PropagateJD(jd, frac float64) (r, v [3]float64, err error) {
	t := (jd-s.JDEpoch)*1440.0 + (frac-s.JDEpochF)*1440.0
	return s.Propagate(t)
}
