// Package crmath has sin, cos, atan2 and pow that are evaluated in
// double-double arithmetic (about 106 bits) and then rounded once, so they
// return the correctly rounded result except when the true value lies
// within about 1e-30 of a rounding midpoint. Go's math package and glibc
// both aim for "within an ulp or so" and so disagree with each other in a
// quarter to a third of calls; two correctly rounded libraries agree.
package crmath

import (
	"math"
	"math/big"
)

// dd is an unevaluated sum hi + lo with |lo| <= ulp(hi)/2.
type dd struct{ hi, lo float64 }

func twoSum(a, b float64) dd {
	s := a + b
	bb := s - a
	return dd{s, (a - (s - bb)) + (b - bb)}
}

func quickTwoSum(a, b float64) dd {
	s := a + b
	return dd{s, b - (s - a)}
}

func twoProd(a, b float64) dd {
	p := a * b
	return dd{p, math.FMA(a, b, -p)}
}

func add(a, b dd) dd {
	s := twoSum(a.hi, b.hi)
	t := twoSum(a.lo, b.lo)
	s.lo += t.hi
	s = quickTwoSum(s.hi, s.lo)
	s.lo += t.lo
	return quickTwoSum(s.hi, s.lo)
}

func neg(a dd) dd { return dd{-a.hi, -a.lo} }

func sub(a, b dd) dd { return add(a, neg(b)) }

func mul(a, b dd) dd {
	p := twoProd(a.hi, b.hi)
	p.lo += a.hi*b.lo + a.lo*b.hi
	return quickTwoSum(p.hi, p.lo)
}

func mulF(a dd, b float64) dd {
	p := twoProd(a.hi, b)
	p.lo += a.lo * b
	return quickTwoSum(p.hi, p.lo)
}

func div(a, b dd) dd {
	q1 := a.hi / b.hi
	r := sub(a, mulF(b, q1))
	q2 := r.hi / b.hi
	r = sub(r, mulF(b, q2))
	q3 := r.hi / b.hi
	q := quickTwoSum(q1, q2)
	return add(q, dd{q3, 0})
}

func sqrtDD(a dd) dd {
	if a.hi <= 0 {
		return dd{math.Sqrt(a.hi), 0}
	}
	x := math.Sqrt(a.hi)
	// one Newton step on the double estimate: x + (a - x^2) / (2x)
	r := sub(a, twoProd(x, x))
	return quickTwoSum(x, r.hi/(2*x))
}

// round returns the double nearest hi + lo.
func (a dd) round() float64 { return a.hi + a.lo }

// fromDecimal splits a long decimal constant into a double-double, and
// returns the remaining bits as two more doubles for argument reduction.
func fromDecimal(s string) [4]float64 {
	v, _, err := big.ParseFloat(s, 10, 400, big.ToNearestEven)
	if err != nil {
		panic(err)
	}
	var out [4]float64
	for i := range out {
		f, _ := v.Float64()
		out[i] = f
		v.Sub(v, new(big.Float).SetPrec(400).SetFloat64(f))
	}
	return out
}

const piDigits = "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651328230664709384460955058223172535940812848111745028410270193852110555964462294895493038196"

const ln2Digits = "0.69314718055994530941723212145817656807550013436025525412068000949339362196969471560586332699641868754200148102057068573368552023575813055703267075163507596193072757082837143519030703862389167347112335"

var (
	pio2Parts [4]float64 // pi/2 = sum of these to ~210 bits
	piDD      dd
	pio2DD    dd
	ln2DD     dd
	invFact   [32]dd // 1/n!
	atanTab   [65]dd // atan(i/64)
)

func init() {
	p := fromDecimal(piDigits)
	piDD = dd{p[0], p[1]}
	for i := range p {
		pio2Parts[i] = p[i] / 2
	}
	pio2DD = dd{pio2Parts[0], pio2Parts[1]}
	l := fromDecimal(ln2Digits)
	ln2DD = dd{l[0], l[1]}

	f := new(big.Float).SetPrec(300).SetInt64(1)
	for n := 0; n < len(invFact); n++ {
		if n > 0 {
			f.Mul(f, new(big.Float).SetPrec(300).SetInt64(int64(n)))
		}
		q := new(big.Float).SetPrec(300).Quo(new(big.Float).SetPrec(300).SetInt64(1), f)
		hi, _ := q.Float64()
		q.Sub(q, new(big.Float).SetPrec(300).SetFloat64(hi))
		lo, _ := q.Float64()
		invFact[n] = dd{hi, lo}
	}
	for i := range atanTab {
		atanTab[i] = atanSlow(div(dd{float64(i), 0}, dd{64, 0}))
	}
}

// atanSlow computes atan(t) for 0 <= t <= 1 by halving the argument four
// times (atan t = 2 atan(t / (1 + sqrt(1 + t^2)))) and summing the series.
// It is only used to build the table.
func atanSlow(t dd) dd {
	one := dd{1, 0}
	for i := 0; i < 4; i++ {
		t = div(t, add(one, sqrtDD(add(one, mul(t, t)))))
	}
	t2 := mul(t, t)
	sum := dd{0, 0}
	for n := 41; n >= 1; n -= 2 {
		term := div(one, dd{float64(n), 0})
		if (n/2)%2 == 1 {
			term = neg(term)
		}
		sum = add(mul(sum, t2), term)
	}
	return mulF(mul(sum, t), 16)
}
