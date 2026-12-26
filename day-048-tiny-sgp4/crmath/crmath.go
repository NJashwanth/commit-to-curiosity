package crmath

import "math"

// reduce returns r = x - k pi/2 as a double-double, and k mod 4. It is
// exact enough for |x| < 2^30: pi/2 is carried to about 210 bits and every
// product k * part is formed exactly with an FMA.
func reduce(x float64) (dd, int) {
	k := math.Round(x * (2 / math.Pi))
	p := twoProd(k, pio2Parts[0])
	r := add(twoSum(x, -p.hi), dd{-p.lo, 0})
	for _, part := range pio2Parts[1:] {
		r = add(r, neg(twoProd(k, part)))
	}
	q := int(math.Mod(k, 4))
	if q < 0 {
		q += 4
	}
	return r, q
}

// sinPoly and cosPoly evaluate the Taylor series for |r| <= pi/4 to
// about 1e-34.
func sinPoly(r dd) dd {
	r2 := mul(r, r)
	s := invFact[29]
	for n := 27; n >= 1; n -= 2 {
		c := invFact[n]
		if (n/2)%2 == 1 {
			c = neg(c)
		}
		s = add(mul(s, r2), c)
	}
	return mul(s, r)
}

func cosPoly(r dd) dd {
	r2 := mul(r, r)
	s := invFact[28]
	for n := 26; n >= 0; n -= 2 {
		c := invFact[n]
		if (n/2)%2 == 1 {
			c = neg(c)
		}
		s = add(mul(s, r2), c)
	}
	return s
}

const maxReduce = 1 << 30

func sinCosDD(x float64) (sin, cos dd) {
	r, q := reduce(x)
	s, c := sinPoly(r), cosPoly(r)
	switch q {
	case 0:
		return s, c
	case 1:
		return c, neg(s)
	case 2:
		return neg(s), neg(c)
	default:
		return neg(c), s
	}
}

// Sin returns the correctly rounded sine of x.
func Sin(x float64) float64 {
	if x == 0 || math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) >= maxReduce {
		return math.Sin(x)
	}
	if math.Abs(x) < 1e-8 {
		// sin x = x - x^3/6 rounds to x or its neighbour; do it in dd
		return sub(dd{x, 0}, mulF(mulF(twoProd(x, x), x), 1.0/6)).round()
	}
	s, _ := sinCosDD(x)
	return s.round()
}

// Cos returns the correctly rounded cosine of x.
func Cos(x float64) float64 {
	if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) >= maxReduce {
		return math.Cos(x)
	}
	_, c := sinCosDD(x)
	return c.round()
}

// atanDD returns atan(t) for a double-double 0 <= t <= 1 using the table
// atan(i/64) and atan t = atan c + atan((t - c) / (1 + t c)).
func atanDD(t dd) dd {
	i := int(math.Round(t.hi * 64))
	c := float64(i) / 64
	u := div(sub(t, dd{c, 0}), add(dd{1, 0}, mulF(t, c)))
	u2 := mul(u, u)
	// |u| <= 1/128: u^19/19 < 1e-41
	s := div(dd{1, 0}, dd{19, 0})
	for n := 17; n >= 1; n -= 2 {
		term := div(dd{1, 0}, dd{float64(n), 0})
		if (n/2)%2 == 1 {
			term = neg(term)
		}
		s = add(mul(s, u2), term)
	}
	return add(atanTab[i], mul(s, u))
}

// Atan2 returns the correctly rounded angle of (x, y).
func Atan2(y, x float64) float64 {
	if y == 0 || x == 0 || math.IsNaN(x) || math.IsNaN(y) || math.IsInf(x, 0) || math.IsInf(y, 0) {
		return math.Atan2(y, x)
	}
	ax, ay := math.Abs(x), math.Abs(y)
	// keep the quotient away from underflow and overflow
	if e := math.Ilogb(ay) - math.Ilogb(ax); e > 900 || e < -900 {
		return math.Atan2(y, x)
	}
	var a dd
	if ay <= ax {
		a = atanDD(div(dd{ay, 0}, dd{ax, 0}))
	} else {
		a = sub(pio2DD, atanDD(div(dd{ax, 0}, dd{ay, 0})))
	}
	if x < 0 {
		a = sub(piDD, a)
	}
	if y < 0 {
		a = neg(a)
	}
	return a.round()
}

// expDD returns e^z for a double-double z with |z| < 700.
func expDD(z dd) dd {
	k := math.Round(z.hi / ln2DD.hi)
	r := sub(z, add(twoProd(k, ln2DD.hi), twoProd(k, ln2DD.lo)))
	// scale down by 2^10 so the series converges in a few terms
	s := dd{math.Ldexp(r.hi, -10), math.Ldexp(r.lo, -10)}
	e := invFact[11]
	for n := 10; n >= 1; n-- {
		e = add(mul(e, s), invFact[n])
	}
	e = mul(e, s) // expm1(s)
	for i := 0; i < 10; i++ {
		// expm1(2s) = 2 expm1(s) + expm1(s)^2
		e = add(mulF(e, 2), mul(e, e))
	}
	v := add(dd{1, 0}, e)
	ki := int(k)
	return dd{math.Ldexp(v.hi, ki), math.Ldexp(v.lo, ki)}
}

// logDD returns ln x for a finite x > 0, from a double estimate refined by
// one Newton step: y + x e^-y - 1.
func logDD(x float64) dd {
	m, e := math.Frexp(x) // x = m 2^e, 0.5 <= m < 1
	if m < math.Sqrt2/2 {
		m *= 2
		e--
	}
	y := math.Log(m)
	t := mul(dd{m, 0}, expDD(dd{-y, 0}))
	ly := add(dd{y, 0}, sub(t, dd{1, 0}))
	return add(ly, mulF(ln2DD, float64(e)))
}

// Pow returns the correctly rounded x^y for finite x > 0; other cases go
// to math.Pow, whose special cases follow C99 like glibc's.
func Pow(x, y float64) float64 {
	if !(x > 0) || math.IsInf(x, 0) || math.IsNaN(y) || math.IsInf(y, 0) || x == 1 || y == 0 {
		return math.Pow(x, y)
	}
	if y == 1 {
		return x
	}
	z := mulF(logDD(x), y)
	if z.hi > 709 || z.hi < -708 {
		return math.Pow(x, y)
	}
	return expDD(z).round()
}
