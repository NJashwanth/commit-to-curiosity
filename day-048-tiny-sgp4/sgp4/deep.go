package sgp4

import "math"

// dscomOut holds the deep space common items that dsinit needs but the
// satellite does not keep.
type dscomOut struct {
	snodm, cnodm, sinim, cosim, sinomm, cosomm, day, em, emsq, gam, rtemsq float64
	s1, s2, s3, s4, s5, s6, s7                                             float64
	ss1, ss2, ss3, ss4, ss5, ss6, ss7                                      float64
	sz1, sz2, sz3, sz11, sz12, sz13, sz21, sz22, sz23, sz31, sz32, sz33    float64
	nm                                                                     float64
	z1, z2, z3, z11, z12, z13, z21, z22, z23, z31, z32, z33                float64
}

// dscom computes the lunar and solar terms shared by the secular and
// periodic parts of SDP4: the third-body geometry at epoch and the
// coefficients of the long period periodics.
func (s *Satellite) dscom(epoch, ep, argpp, tc, inclp, nodep, np float64) dscomOut {
	const (
		zes    = 0.01675
		zel    = 0.05490
		c1ss   = 2.9864797e-6
		c1l    = 4.7968065e-7
		zsinis = 0.39785416
		zcosis = 0.91744867
		zcosgs = 0.1945905
		zsings = -0.98088458
	)
	var o dscomOut
	o.nm = np
	o.em = ep
	o.snodm = math.Sin(nodep)
	o.cnodm = math.Cos(nodep)
	o.sinomm = math.Sin(argpp)
	o.cosomm = math.Cos(argpp)
	o.sinim = math.Sin(inclp)
	o.cosim = math.Cos(inclp)
	o.emsq = o.em * o.em
	betasq := 1.0 - o.emsq
	o.rtemsq = math.Sqrt(betasq)

	// initialize lunar solar terms
	s.peo, s.pinco, s.plo, s.pgho, s.pho = 0, 0, 0, 0, 0
	o.day = epoch + 18261.5 + tc/1440.0
	xnodce := math.Mod(4.5236020-9.2422029e-4*o.day, twoPi)
	stem := math.Sin(xnodce)
	ctem := math.Cos(xnodce)
	zcosil := 0.91375164 - 0.03568096*ctem
	zsinil := math.Sqrt(1.0 - zcosil*zcosil)
	zsinhl := 0.089683511 * stem / zsinil
	zcoshl := math.Sqrt(1.0 - zsinhl*zsinhl)
	o.gam = 5.8351514 + 0.0019443680*o.day
	zx := 0.39785416 * stem / zsinil
	zy := zcoshl*ctem + 0.91744867*zsinhl*stem
	zx = math.Atan2(zx, zy)
	zx = o.gam + zx - xnodce
	zcosgl := math.Cos(zx)
	zsingl := math.Sin(zx)

	// do solar terms, then lunar terms
	zcosg := zcosgs
	zsing := zsings
	zcosi := zcosis
	zsini := zsinis
	zcosh := o.cnodm
	zsinh := o.snodm
	cc := c1ss
	xnoi := 1.0 / o.nm

	cosim, sinim, cosomm, sinomm, emsq, em := o.cosim, o.sinim, o.cosomm, o.sinomm, o.emsq, o.em
	for lsflg := 1; lsflg <= 2; lsflg++ {
		a1 := zcosg*zcosh + zsing*zcosi*zsinh
		a3 := -zsing*zcosh + zcosg*zcosi*zsinh
		a7 := -zcosg*zsinh + zsing*zcosi*zcosh
		a8 := zsing * zsini
		a9 := zsing*zsinh + zcosg*zcosi*zcosh
		a10 := zcosg * zsini
		a2 := cosim*a7 + sinim*a8
		a4 := cosim*a9 + sinim*a10
		a5 := -sinim*a7 + cosim*a8
		a6 := -sinim*a9 + cosim*a10

		x1 := a1*cosomm + a2*sinomm
		x2 := a3*cosomm + a4*sinomm
		x3 := -a1*sinomm + a2*cosomm
		x4 := -a3*sinomm + a4*cosomm
		x5 := a5 * sinomm
		x6 := a6 * sinomm
		x7 := a5 * cosomm
		x8 := a6 * cosomm

		o.z31 = 12.0*x1*x1 - 3.0*x3*x3
		o.z32 = 24.0*x1*x2 - 6.0*x3*x4
		o.z33 = 12.0*x2*x2 - 3.0*x4*x4
		o.z1 = 3.0*(a1*a1+a2*a2) + o.z31*emsq
		o.z2 = 6.0*(a1*a3+a2*a4) + o.z32*emsq
		o.z3 = 3.0*(a3*a3+a4*a4) + o.z33*emsq
		o.z11 = -6.0*a1*a5 + emsq*(-24.0*x1*x7-6.0*x3*x5)
		o.z12 = -6.0*(a1*a6+a3*a5) + emsq*
			(-24.0*(x2*x7+x1*x8)-6.0*(x3*x6+x4*x5))
		o.z13 = -6.0*a3*a6 + emsq*(-24.0*x2*x8-6.0*x4*x6)
		o.z21 = 6.0*a2*a5 + emsq*(24.0*x1*x5-6.0*x3*x7)
		o.z22 = 6.0*(a4*a5+a2*a6) + emsq*
			(24.0*(x2*x5+x1*x6)-6.0*(x4*x7+x3*x8))
		o.z23 = 6.0*a4*a6 + emsq*(24.0*x2*x6-6.0*x4*x8)
		o.z1 = o.z1 + o.z1 + betasq*o.z31
		o.z2 = o.z2 + o.z2 + betasq*o.z32
		o.z3 = o.z3 + o.z3 + betasq*o.z33
		o.s3 = cc * xnoi
		o.s2 = -0.5 * o.s3 / o.rtemsq
		o.s4 = o.s3 * o.rtemsq
		o.s1 = -15.0 * em * o.s4
		o.s5 = x1*x3 + x2*x4
		o.s6 = x2*x3 + x1*x4
		o.s7 = x2*x4 - x1*x3

		// do lunar terms
		if lsflg == 1 {
			o.ss1, o.ss2, o.ss3, o.ss4, o.ss5, o.ss6, o.ss7 = o.s1, o.s2, o.s3, o.s4, o.s5, o.s6, o.s7
			o.sz1, o.sz2, o.sz3 = o.z1, o.z2, o.z3
			o.sz11, o.sz12, o.sz13 = o.z11, o.z12, o.z13
			o.sz21, o.sz22, o.sz23 = o.z21, o.z22, o.z23
			o.sz31, o.sz32, o.sz33 = o.z31, o.z32, o.z33
			zcosg = zcosgl
			zsing = zsingl
			zcosi = zcosil
			zsini = zsinil
			zcosh = zcoshl*o.cnodm + zsinhl*o.snodm
			zsinh = o.snodm*zcoshl - o.cnodm*zsinhl
			cc = c1l
		}
	}

	s.zmol = math.Mod(4.7199672+0.22997150*o.day-o.gam, twoPi)
	s.zmos = math.Mod(6.2565837+0.017201977*o.day, twoPi)

	// solar terms
	s.se2 = 2.0 * o.ss1 * o.ss6
	s.se3 = 2.0 * o.ss1 * o.ss7
	s.si2 = 2.0 * o.ss2 * o.sz12
	s.si3 = 2.0 * o.ss2 * (o.sz13 - o.sz11)
	s.sl2 = -2.0 * o.ss3 * o.sz2
	s.sl3 = -2.0 * o.ss3 * (o.sz3 - o.sz1)
	s.sl4 = -2.0 * o.ss3 * (-21.0 - 9.0*emsq) * zes
	s.sgh2 = 2.0 * o.ss4 * o.sz32
	s.sgh3 = 2.0 * o.ss4 * (o.sz33 - o.sz31)
	s.sgh4 = -18.0 * o.ss4 * zes
	s.sh2 = -2.0 * o.ss2 * o.sz22
	s.sh3 = -2.0 * o.ss2 * (o.sz23 - o.sz21)

	// lunar terms
	s.ee2 = 2.0 * o.s1 * o.s6
	s.e3 = 2.0 * o.s1 * o.s7
	s.xi2 = 2.0 * o.s2 * o.z12
	s.xi3 = 2.0 * o.s2 * (o.z13 - o.z11)
	s.xl2 = -2.0 * o.s3 * o.z2
	s.xl3 = -2.0 * o.s3 * (o.z3 - o.z1)
	s.xl4 = -2.0 * o.s3 * (-21.0 - 9.0*emsq) * zel
	s.xgh2 = 2.0 * o.s4 * o.z32
	s.xgh3 = 2.0 * o.s4 * (o.z33 - o.z31)
	s.xgh4 = -18.0 * o.s4 * zel
	s.xh2 = -2.0 * o.s2 * o.z22
	s.xh3 = -2.0 * o.s2 * (o.z23 - o.z21)
	return o
}

// dpper adds the lunar-solar long period periodics to the mean elements.
// By design they are zero at epoch. Below 0.2 rad of inclination it uses
// Lyddane's modification to avoid the singularity at zero inclination.
func (s *Satellite) dpper(t float64, init byte, ep, inclp, nodep, argpp, mp float64) (float64, float64, float64, float64, float64) {
	const (
		zns = 1.19459e-5
		zes = 0.01675
		znl = 1.5835218e-4
		zel = 0.05490
	)
	// calculate time varying periodics
	zm := s.zmos + zns*t
	if init == 'y' {
		zm = s.zmos
	}
	zf := zm + 2.0*zes*math.Sin(zm)
	sinzf := math.Sin(zf)
	f2 := 0.5*sinzf*sinzf - 0.25
	f3 := -0.5 * sinzf * math.Cos(zf)
	ses := s.se2*f2 + s.se3*f3
	sis := s.si2*f2 + s.si3*f3
	sls := s.sl2*f2 + s.sl3*f3 + s.sl4*sinzf
	sghs := s.sgh2*f2 + s.sgh3*f3 + s.sgh4*sinzf
	shs := s.sh2*f2 + s.sh3*f3
	zm = s.zmol + znl*t
	if init == 'y' {
		zm = s.zmol
	}
	zf = zm + 2.0*zel*math.Sin(zm)
	sinzf = math.Sin(zf)
	f2 = 0.5*sinzf*sinzf - 0.25
	f3 = -0.5 * sinzf * math.Cos(zf)
	sel := s.ee2*f2 + s.e3*f3
	sil := s.xi2*f2 + s.xi3*f3
	sll := s.xl2*f2 + s.xl3*f3 + s.xl4*sinzf
	sghl := s.xgh2*f2 + s.xgh3*f3 + s.xgh4*sinzf
	shll := s.xh2*f2 + s.xh3*f3
	pe := ses + sel
	pinc := sis + sil
	pl := sls + sll
	pgh := sghs + sghl
	ph := shs + shll

	if init == 'n' {
		pe = pe - s.peo
		pinc = pinc - s.pinco
		pl = pl - s.plo
		pgh = pgh - s.pgho
		ph = ph - s.pho
		inclp = inclp + pinc
		ep = ep + pe
		sinip := math.Sin(inclp)
		cosip := math.Cos(inclp)

		// apply periodics directly; the GSFC choice uses the perturbed
		// inclination for the 0.2 rad test
		if inclp >= 0.2 {
			ph = ph / sinip
			pgh = pgh - cosip*ph
			argpp = argpp + pgh
			nodep = nodep + ph
			mp = mp + pl
		} else {
			// apply periodics with Lyddane modification
			sinop := math.Sin(nodep)
			cosop := math.Cos(nodep)
			alfdp := sinip * sinop
			betdp := sinip * cosop
			dalf := ph*cosop + pinc*cosip*sinop
			dbet := -ph*sinop + pinc*cosip*cosop
			alfdp = alfdp + dalf
			betdp = betdp + dbet
			nodep = math.Mod(nodep, twoPi)
			// sgp4fix for afspc written intrinsic functions
			if nodep < 0.0 && s.OpsMode == 'a' {
				nodep = nodep + twoPi
			}
			xls := mp + argpp + cosip*nodep
			dls := pl + pgh - pinc*nodep*sinip
			xls = xls + dls
			xnoh := nodep
			nodep = math.Atan2(alfdp, betdp)
			if nodep < 0.0 && s.OpsMode == 'a' {
				nodep = nodep + twoPi
			}
			if math.Abs(xnoh-nodep) > math.Pi {
				if nodep < xnoh {
					nodep = nodep + twoPi
				} else {
					nodep = nodep - twoPi
				}
			}
			mp = mp + pl
			argpp = xls - mp - cosip*nodep
		}
	}
	return ep, inclp, nodep, argpp, mp
}

// deepInit runs dscom, dpper and dsinit for an orbit with a period of
// 225 minutes or more.
func (s *Satellite) deepInit(epoch, eccsq, xpidot float64) error {
	tc := 0.0
	inclm := s.Inclo
	o := s.dscom(epoch, s.Ecco, s.ArgPo, tc, s.Inclo, s.NodeO, s.NoUnkozai)
	s.Ecco, s.Inclo, s.NodeO, s.ArgPo, s.Mo = s.dpper(s.t, s.init, s.Ecco, s.Inclo, s.NodeO, s.ArgPo, s.Mo)
	s.dsinit(o, tc, xpidot, eccsq, inclm)
	return nil
}

// dsinit sets up the deep space secular rates and, for satellites in one
// or two revolution per day resonance, the coefficients of the resonance
// integrator.
func (s *Satellite) dsinit(o dscomOut, tc, xpidot, eccsq, inclm float64) {
	const (
		q22    = 1.7891679e-6
		q31    = 2.1460748e-6
		q33    = 2.2123015e-7
		root22 = 1.7891679e-6
		root44 = 7.3636953e-9
		root54 = 2.1765803e-9
		rptim  = 4.37526908801129966e-3 // 7.29211514668855e-5 rad/sec
		root32 = 3.7393792e-7
		root52 = 1.1428639e-7
		znl    = 1.5835218e-4
		zns    = 1.19459e-5
	)
	x2o3 := 2.0 / 3.0
	cosim, emsq, sinim := o.cosim, o.emsq, o.sinim
	em, nm := o.em, o.nm
	argpm, nodem, mm := 0.0, 0.0, 0.0
	t := s.t

	// deep space initialization
	s.irez = 0
	if nm < 0.0052359877 && nm > 0.0034906585 {
		s.irez = 1
	}
	if nm >= 8.26e-3 && nm <= 9.24e-3 && em >= 0.5 {
		s.irez = 2
	}

	// solar terms
	ses := o.ss1 * zns * o.ss5
	sis := o.ss2 * zns * (o.sz11 + o.sz13)
	sls := -zns * o.ss3 * (o.sz1 + o.sz3 - 14.0 - 6.0*emsq)
	sghs := o.ss4 * zns * (o.sz31 + o.sz33 - 6.0)
	shs := -zns * o.ss2 * (o.sz21 + o.sz23)
	// sgp4fix for 180 deg incl
	if inclm < 5.2359877e-2 || inclm > math.Pi-5.2359877e-2 {
		shs = 0.0
	}
	if sinim != 0.0 {
		shs = shs / sinim
	}
	sgs := sghs - cosim*shs

	// lunar terms
	s.dedt = ses + o.s1*znl*o.s5
	s.didt = sis + o.s2*znl*(o.z11+o.z13)
	s.dmdt = sls - znl*o.s3*(o.z1+o.z3-14.0-6.0*emsq)
	sghl := o.s4 * znl * (o.z31 + o.z33 - 6.0)
	shll := -znl * o.s2 * (o.z21 + o.z23)
	if inclm < 5.2359877e-2 || inclm > math.Pi-5.2359877e-2 {
		shll = 0.0
	}
	s.domdt = sgs + sghl
	s.dnodt = shs
	if sinim != 0.0 {
		s.domdt = s.domdt - cosim/sinim*shll
		s.dnodt = s.dnodt + shll/sinim
	}

	// calculate deep space resonance effects
	theta := math.Mod(s.gsto+tc*rptim, twoPi)
	em = em + s.dedt*t
	inclm = inclm + s.didt*t
	argpm = argpm + s.domdt*t
	nodem = nodem + s.dnodt*t
	mm = mm + s.dmdt*t
	_, _, _, _ = argpm, nodem, mm, inclm

	if s.irez == 0 {
		return
	}
	aonv := math.Pow(nm/s.Grav.Xke, x2o3)

	// geopotential resonance for 12 hour orbits
	if s.irez == 2 {
		cosisq := cosim * cosim
		emo := em
		em = s.Ecco
		emsqo := emsq
		emsq = eccsq
		eoc := em * emsq
		g201 := -0.306 - (em-0.64)*0.440
		var g211, g310, g322, g410, g422, g520, g521, g532, g533 float64
		if em <= 0.65 {
			g211 = 3.616 - 13.2470*em + 16.2900*emsq
			g310 = -19.302 + 117.3900*em - 228.4190*emsq + 156.5910*eoc
			g322 = -18.9068 + 109.7927*em - 214.6334*emsq + 146.5816*eoc
			g410 = -41.122 + 242.6940*em - 471.0940*emsq + 313.9530*eoc
			g422 = -146.407 + 841.8800*em - 1629.014*emsq + 1083.4350*eoc
			g520 = -532.114 + 3017.977*em - 5740.032*emsq + 3708.2760*eoc
		} else {
			g211 = -72.099 + 331.819*em - 508.738*emsq + 266.724*eoc
			g310 = -346.844 + 1582.851*em - 2415.925*emsq + 1246.113*eoc
			g322 = -342.585 + 1554.908*em - 2366.899*emsq + 1215.972*eoc
			g410 = -1052.797 + 4758.686*em - 7193.992*emsq + 3651.957*eoc
			g422 = -3581.690 + 16178.110*em - 24462.770*emsq + 12422.520*eoc
			if em > 0.715 {
				g520 = -5149.66 + 29936.92*em - 54087.36*emsq + 31324.56*eoc
			} else {
				g520 = 1464.74 - 4664.75*em + 3763.64*emsq
			}
		}
		if em < 0.7 {
			g533 = -919.22770 + 4988.6100*em - 9064.7700*emsq + 5542.21*eoc
			g521 = -822.71072 + 4568.6173*em - 8491.4146*emsq + 5337.524*eoc
			g532 = -853.66600 + 4690.2500*em - 8624.7700*emsq + 5341.4*eoc
		} else {
			g533 = -37995.780 + 161616.52*em - 229838.20*emsq + 109377.94*eoc
			g521 = -51752.104 + 218913.95*em - 309468.16*emsq + 146349.42*eoc
			g532 = -40023.880 + 170470.89*em - 242699.48*emsq + 115605.82*eoc
		}

		sini2 := sinim * sinim
		f220 := 0.75 * (1.0 + 2.0*cosim + cosisq)
		f221 := 1.5 * sini2
		f321 := 1.875 * sinim * (1.0 - 2.0*cosim - 3.0*cosisq)
		f322 := -1.875 * sinim * (1.0 + 2.0*cosim - 3.0*cosisq)
		f441 := 35.0 * sini2 * f220
		f442 := 39.3750 * sini2 * sini2
		f522 := 9.84375 * sinim * (sini2*(1.0-2.0*cosim-5.0*cosisq) +
			0.33333333*(-2.0+4.0*cosim+6.0*cosisq))
		f523 := sinim * (4.92187512*sini2*(-2.0-4.0*cosim+
			10.0*cosisq) + 6.56250012*(1.0+2.0*cosim-3.0*cosisq))
		f542 := 29.53125 * sinim * (2.0 - 8.0*cosim + cosisq*
			(-12.0+8.0*cosim+10.0*cosisq))
		f543 := 29.53125 * sinim * (-2.0 - 8.0*cosim + cosisq*
			(12.0+8.0*cosim-10.0*cosisq))
		xno2 := nm * nm
		ainv2 := aonv * aonv
		temp1 := 3.0 * xno2 * ainv2
		temp := temp1 * root22
		s.d2201 = temp * f220 * g201
		s.d2211 = temp * f221 * g211
		temp1 = temp1 * aonv
		temp = temp1 * root32
		s.d3210 = temp * f321 * g310
		s.d3222 = temp * f322 * g322
		temp1 = temp1 * aonv
		temp = 2.0 * temp1 * root44
		s.d4410 = temp * f441 * g410
		s.d4422 = temp * f442 * g422
		temp1 = temp1 * aonv
		temp = temp1 * root52
		s.d5220 = temp * f522 * g520
		s.d5232 = temp * f523 * g532
		temp = 2.0 * temp1 * root54
		s.d5421 = temp * f542 * g521
		s.d5433 = temp * f543 * g533
		s.xlamo = math.Mod(s.Mo+s.NodeO+s.NodeO-theta-theta, twoPi)
		s.xfact = s.mdot + s.dmdt + 2.0*(s.nodedot+s.dnodt-rptim) - s.NoUnkozai
		em = emo
		emsq = emsqo
	}

	// synchronous resonance terms
	if s.irez == 1 {
		g200 := 1.0 + emsq*(-2.5+0.8125*emsq)
		g310 := 1.0 + 2.0*emsq
		g300 := 1.0 + emsq*(-6.0+6.60937*emsq)
		f220 := 0.75 * (1.0 + cosim) * (1.0 + cosim)
		f311 := 0.9375*sinim*sinim*(1.0+3.0*cosim) - 0.75*(1.0+cosim)
		f330 := 1.0 + cosim
		f330 = 1.875 * f330 * f330 * f330
		s.del1 = 3.0 * nm * nm * aonv * aonv
		s.del2 = 2.0 * s.del1 * f220 * g200 * q22
		s.del3 = 3.0 * s.del1 * f330 * g300 * q33 * aonv
		s.del1 = s.del1 * f311 * g310 * q31 * aonv
		s.xlamo = math.Mod(s.Mo+s.NodeO+s.ArgPo-theta, twoPi)
		s.xfact = s.mdot + xpidot - rptim + s.dmdt + s.domdt + s.dnodt - s.NoUnkozai
	}

	// for sgp4, initialize the integrator
	s.xli = s.xlamo
	s.xni = s.NoUnkozai
	s.atime = 0.0
}

// dspace applies the deep space secular effects and integrates the
// resonance terms (Euler-Maclaurin steps of 720 minutes, restarted from
// epoch when time moves backwards past the last step).
func (s *Satellite) dspace(t, tc, em, argpm, inclm, mm, nodem float64) (float64, float64, float64, float64, float64, float64) {
	const (
		fasx2 = 0.13130908
		fasx4 = 2.8843198
		fasx6 = 0.37448087
		g22   = 5.7686396
		g32   = 0.95240898
		g44   = 1.8014998
		g52   = 1.0508330
		g54   = 4.4108898
		rptim = 4.37526908801129966e-3
		stepp = 720.0
		stepn = -720.0
		step2 = 259200.0
	)
	nm := s.NoUnkozai
	dndt := 0.0
	theta := math.Mod(s.gsto+tc*rptim, twoPi)
	em = em + s.dedt*t
	inclm = inclm + s.didt*t
	argpm = argpm + s.domdt*t
	nodem = nodem + s.dnodt*t
	mm = mm + s.dmdt*t

	if s.irez == 0 {
		return em, argpm, inclm, mm, nodem, nm
	}
	ft := 0.0
	// epoch restart
	if s.atime == 0.0 || t*s.atime <= 0.0 || math.Abs(t) < math.Abs(s.atime) {
		s.atime = 0.0
		s.xni = s.NoUnkozai
		s.xli = s.xlamo
	}
	delt := stepn
	if t > 0.0 {
		delt = stepp
	}
	var xndt, xldot, xnddt float64
	for {
		// dot terms calculated
		if s.irez != 2 {
			// near-synchronous resonance terms
			xndt = s.del1*math.Sin(s.xli-fasx2) + s.del2*math.Sin(2.0*(s.xli-fasx4)) +
				s.del3*math.Sin(3.0*(s.xli-fasx6))
			xldot = s.xni + s.xfact
			xnddt = s.del1*math.Cos(s.xli-fasx2) +
				2.0*s.del2*math.Cos(2.0*(s.xli-fasx4)) +
				3.0*s.del3*math.Cos(3.0*(s.xli-fasx6))
			xnddt = xnddt * xldot
		} else {
			// near-half-day resonance terms
			xomi := s.ArgPo + s.argpdot*s.atime
			x2omi := xomi + xomi
			x2li := s.xli + s.xli
			xndt = s.d2201*math.Sin(x2omi+s.xli-g22) + s.d2211*math.Sin(s.xli-g22) +
				s.d3210*math.Sin(xomi+s.xli-g32) + s.d3222*math.Sin(-xomi+s.xli-g32) +
				s.d4410*math.Sin(x2omi+x2li-g44) + s.d4422*math.Sin(x2li-g44) +
				s.d5220*math.Sin(xomi+s.xli-g52) + s.d5232*math.Sin(-xomi+s.xli-g52) +
				s.d5421*math.Sin(xomi+x2li-g54) + s.d5433*math.Sin(-xomi+x2li-g54)
			xldot = s.xni + s.xfact
			xnddt = s.d2201*math.Cos(x2omi+s.xli-g22) + s.d2211*math.Cos(s.xli-g22) +
				s.d3210*math.Cos(xomi+s.xli-g32) + s.d3222*math.Cos(-xomi+s.xli-g32) +
				s.d5220*math.Cos(xomi+s.xli-g52) + s.d5232*math.Cos(-xomi+s.xli-g52) +
				2.0*(s.d4410*math.Cos(x2omi+x2li-g44)+
					s.d4422*math.Cos(x2li-g44)+s.d5421*math.Cos(xomi+x2li-g54)+
					s.d5433*math.Cos(-xomi+x2li-g54))
			xnddt = xnddt * xldot
		}
		if math.Abs(t-s.atime) < stepp {
			ft = t - s.atime
			break
		}
		// integrator
		s.xli = s.xli + xldot*delt + xndt*step2
		s.xni = s.xni + xndt*delt + xnddt*step2
		s.atime = s.atime + delt
	}
	nm = s.xni + xndt*ft + xnddt*ft*ft*0.5
	xl := s.xli + xldot*ft + xndt*ft*ft*0.5
	if s.irez != 1 {
		mm = xl - 2.0*nodem + 2.0*theta
		dndt = nm - s.NoUnkozai
	} else {
		mm = xl - nodem - argpm + theta
		dndt = nm - s.NoUnkozai
	}
	nm = s.NoUnkozai + dndt
	return em, argpm, inclm, mm, nodem, nm
}
