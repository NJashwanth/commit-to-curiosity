package edwards

import (
	"sync"

	"tiny25519/field"
	"tiny25519/scalar"
)

// The fixed-base table: baseTable[i][j] = (j+1) * 16^i * B for i < 64 and
// j < 8. With the signed radix-16 digits of a scalar, s*B is 64 table
// additions and no doublings at all.
var (
	baseTable     [64][8]affineCached
	baseTableOnce sync.Once
)

func initBaseTable() {
	p := generator
	for i := 0; i < 64; i++ {
		var m Point
		m = p
		for j := 0; j < 8; j++ {
			baseTable[i][j].from(&m)
			m.Add(&m, &p)
		}
		// p = 16 * p for the next row.
		for k := 0; k < 4; k++ {
			p.Double(&p)
		}
	}
}

// lookupAffine returns digit * row-point in constant time: it reads all
// eight entries and keeps the one whose index matches |digit|, then
// negates if the digit is negative. Digit 0 gives the identity (1, 1, 0).
func lookupAffine(row *[8]affineCached, digit int8) affineCached {
	neg := int(uint8(digit) >> 7)
	abs := int(digit) - 2*neg*int(digit) // |digit|
	out := affineCached{YplusX: field.One(), YminusX: field.One()}
	for j := 1; j <= 8; j++ {
		eq := ctEq(abs, j)
		out.YplusX.Select(&row[j-1].YplusX, &out.YplusX, eq)
		out.YminusX.Select(&row[j-1].YminusX, &out.YminusX, eq)
		out.T2d.Select(&row[j-1].T2d, &out.T2d, eq)
	}
	// Negation swaps y+x with y-x and negates 2dxy.
	out.YplusX.Swap(&out.YminusX, neg)
	var nt field.Element
	nt.Negate(&out.T2d)
	out.T2d.Select(&nt, &out.T2d, neg)
	return out
}

// ctEq returns 1 if a == b (small non-negative ints) without branching.
func ctEq(a, b int) int {
	x := uint32(a ^ b)
	return int((uint64(x) - 1) >> 63)
}

// ScalarBaseMult sets p = s*B in constant time.
func (p *Point) ScalarBaseMult(s *scalar.Scalar) *Point {
	baseTableOnce.Do(initBaseTable)
	digits := s.SignedRadix16()
	q := Identity()
	for i := 0; i < 64; i++ {
		c := lookupAffine(&baseTable[i], digits[i])
		q.addAffine(&q, &c)
	}
	*p = q
	return p
}

// ScalarMult sets p = s*q in constant time: a per-call table of 1q..8q,
// four doublings and one masked lookup and addition per radix-16 digit.
func (p *Point) ScalarMult(s *scalar.Scalar, q *Point) *Point {
	var table [8]projCached
	m := *q
	for j := 0; j < 8; j++ {
		table[j].from(&m)
		m.Add(&m, q)
	}
	digits := s.SignedRadix16()
	acc := Identity()
	for i := 63; i >= 0; i-- {
		acc.Double(&acc)
		acc.Double(&acc)
		acc.Double(&acc)
		acc.Double(&acc)
		c := lookupProj(&table, digits[i])
		acc.addCached(&acc, &c)
	}
	*p = acc
	return p
}

func lookupProj(table *[8]projCached, digit int8) projCached {
	neg := int(uint8(digit) >> 7)
	abs := int(digit) - 2*neg*int(digit)
	out := projCached{YplusX: field.One(), YminusX: field.One(), Z: field.One()}
	for j := 1; j <= 8; j++ {
		eq := ctEq(abs, j)
		out.YplusX.Select(&table[j-1].YplusX, &out.YplusX, eq)
		out.YminusX.Select(&table[j-1].YminusX, &out.YminusX, eq)
		out.Z.Select(&table[j-1].Z, &out.Z, eq)
		out.T2d.Select(&table[j-1].T2d, &out.T2d, eq)
	}
	out.YplusX.Swap(&out.YminusX, neg)
	var nt field.Element
	nt.Negate(&out.T2d)
	out.T2d.Select(&nt, &out.T2d, neg)
	return out
}

// Odd multiples 1B, 3B, ..., 127B for the width-8 NAF of the base point.
var (
	baseOdd     [64]affineCached
	baseOddOnce sync.Once
)

func initBaseOdd() {
	var b2 Point
	b2.Double(&generator)
	m := generator
	for i := 0; i < 64; i++ {
		baseOdd[i].from(&m)
		m.Add(&m, &b2)
	}
}

// oddMultiples returns 1q, 3q, ..., 15q for a width-5 NAF.
func oddMultiples(q *Point) [8]projCached {
	var t [8]projCached
	var q2 Point
	q2.Double(q)
	m := *q
	for i := 0; i < 8; i++ {
		t[i].from(&m)
		m.Add(&m, &q2)
	}
	return t
}

// VarTimeDoubleScalarBaseMult sets p = a*A + b*B. It branches on the
// scalars, so it is only for public values: signature verification.
// A width-5 NAF for A and a width-8 NAF against a precomputed table for B
// share one chain of doublings (Straus's trick).
func (p *Point) VarTimeDoubleScalarBaseMult(a *scalar.Scalar, A *Point, b *scalar.Scalar) *Point {
	baseOddOnce.Do(initBaseOdd)
	tA := oddMultiples(A)
	nA := a.NAF(5)
	nB := b.NAF(8)
	i := 255
	for i >= 0 && nA[i] == 0 && nB[i] == 0 {
		i--
	}
	acc := Identity()
	for ; i >= 0; i-- {
		acc.Double(&acc)
		if v := nA[i]; v > 0 {
			acc.addCached(&acc, &tA[v/2])
		} else if v < 0 {
			c := tA[-v/2]
			c.neg()
			acc.addCached(&acc, &c)
		}
		if v := nB[i]; v > 0 {
			acc.addAffine(&acc, &baseOdd[v/2])
		} else if v < 0 {
			acc.subAffine(&acc, &baseOdd[-v/2])
		}
	}
	*p = acc
	return p
}

// VarTimeMultiScalarMult sets p = sum scalars[i] * points[i] with one
// shared doubling chain and a width-5 NAF per term (Straus). Batch
// verification uses it. Only for public values.
func (p *Point) VarTimeMultiScalarMult(scalars []scalar.Scalar, points []Point) *Point {
	if len(scalars) != len(points) {
		panic("edwards: scalars and points differ in length")
	}
	tables := make([][8]projCached, len(points))
	nafs := make([][256]int8, len(points))
	top := -1
	for i := range points {
		tables[i] = oddMultiples(&points[i])
		nafs[i] = scalars[i].NAF(5)
		for j := 255; j > top; j-- {
			if nafs[i][j] != 0 {
				top = j
				break
			}
		}
	}
	acc := Identity()
	for j := top; j >= 0; j-- {
		acc.Double(&acc)
		for i := range points {
			if v := nafs[i][j]; v > 0 {
				acc.addCached(&acc, &tables[i][v/2])
			} else if v < 0 {
				c := tables[i][-v/2]
				c.neg()
				acc.addCached(&acc, &c)
			}
		}
	}
	*p = acc
	return p
}

// IsTorsionFree returns 1 if p lies in the prime-order subgroup, that is
// if L*p is the identity. Only for public points.
func (p *Point) IsTorsionFree() int {
	var q Point
	q.Add(mulLMinus1(p), p)
	return q.IsIdentity()
}

// mulLMinus1 returns (L-1)*p; L itself is not a canonical scalar.
func mulLMinus1(p *Point) *Point {
	o := scalar.Order()
	o[0]--
	var lm1, zero scalar.Scalar
	lm1.SetCanonicalBytes(o[:])
	var q Point
	return q.VarTimeDoubleScalarBaseMult(&lm1, p, &zero)
}
