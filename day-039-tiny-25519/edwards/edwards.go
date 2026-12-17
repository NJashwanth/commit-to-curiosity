// Package edwards implements the group of points on edwards25519,
// -x^2 + y^2 = 1 + d x^2 y^2 with d = -121665/121666, in extended
// coordinates (X:Y:Z:T) with x = X/Z, y = Y/Z and xy = T/Z.
//
// The addition formulas (Hisil, Wong, Carter and Dawson, 2008) are complete
// on this curve: the same code adds any two points, a point to itself and
// the identity, with no special cases to branch on.
package edwards

import (
	"errors"

	"tiny25519/field"
)

// Point is a point in extended coordinates. Use Identity or the decoders;
// the zero value is not a valid point.
type Point struct {
	X, Y, Z, T field.Element
}

var (
	d  = field.FromLimbs(0x34dca135978a3, 0x1a8283b156ebd, 0x5e7a26001c029, 0x739c663a03cbb, 0x52036cee2b6ff)
	d2 = field.FromLimbs(0x69b9426b2f159, 0x35050762add7a, 0x3cf44c0038052, 0x6738cc7407977, 0x2406d9dc56dff)
)

// D returns the curve constant d.
func D() field.Element { return d }

// Identity returns the neutral element (0, 1).
func Identity() Point {
	return Point{Y: field.One(), Z: field.One()}
}

// generatorBytes is the RFC 8032 encoding of B: y = 4/5 and x even.
var generatorBytes = [32]byte{
	0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
	0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
}

var generator = func() Point {
	var p Point
	if _, err := p.SetBytes(generatorBytes[:], Strict); err != nil {
		panic("edwards: bad generator")
	}
	return p
}()

// Generator returns the base point B of order L.
func Generator() Point { return generator }

// DecodeMode says how strictly SetBytes follows RFC 8032 section 5.1.3.
type DecodeMode int

const (
	// Strict rejects y >= p and the "negative zero" encoding (x = 0 with
	// the sign bit set), as RFC 8032 requires.
	Strict DecodeMode = iota
	// Lenient accepts both, as Go's crypto/ed25519 and ZIP 215 do: y is
	// reduced mod p and the sign bit of x = 0 is ignored.
	Lenient
)

// Decoding errors.
var (
	ErrLength       = errors.New("edwards: encoding must be 32 bytes")
	ErrNotOnCurve   = errors.New("edwards: not a point on the curve")
	ErrNonCanonical = errors.New("edwards: non-canonical encoding (y >= p)")
	ErrNegativeZero = errors.New("edwards: x is zero but the sign bit is set")
)

// SetBytes decodes a 32-byte point encoding: the low 255 bits are y, the
// top bit is the sign (parity) of x. x is recovered from
// x^2 = (y^2 - 1) / (d y^2 + 1).
func (p *Point) SetBytes(b []byte, mode DecodeMode) (*Point, error) {
	if len(b) != 32 {
		return nil, ErrLength
	}
	if mode == Strict && !field.IsCanonical(b) {
		return nil, ErrNonCanonical
	}
	var y, y2, u, v, x field.Element
	y.SetBytes(b)
	y2.Square(&y)
	one := field.One()
	u.Sub(&y2, &one)
	v.Mul(&y2, &d)
	v.Add(&v, &one)
	if _, ok := x.SqrtRatio(&u, &v); ok == 0 {
		return nil, ErrNotOnCurve
	}
	sign := int(b[31] >> 7)
	if mode == Strict && x.IsZero() == 1 && sign == 1 {
		return nil, ErrNegativeZero
	}
	var nx field.Element
	nx.Negate(&x)
	x.Select(&nx, &x, sign) // SqrtRatio returned the even root
	p.X = x
	p.Y = y
	p.Z = field.One()
	p.T.Mul(&x, &y)
	return p, nil
}

// Bytes returns the canonical encoding of p.
func (p *Point) Bytes() [32]byte {
	var zinv, x, y field.Element
	zinv.Invert(&p.Z)
	x.Mul(&p.X, &zinv)
	y.Mul(&p.Y, &zinv)
	out := y.Bytes()
	out[31] |= byte(x.IsNegative() << 7)
	return out
}

// Equal returns 1 if p and q are the same point. Projective coordinates
// are compared by cross multiplication, so no inversion is needed.
func (p *Point) Equal(q *Point) int {
	var a, b, c, e field.Element
	a.Mul(&p.X, &q.Z)
	b.Mul(&q.X, &p.Z)
	c.Mul(&p.Y, &q.Z)
	e.Mul(&q.Y, &p.Z)
	return a.Equal(&b) & c.Equal(&e)
}

// IsIdentity returns 1 if p is the neutral element.
func (p *Point) IsIdentity() int {
	id := Identity()
	return p.Equal(&id)
}

// Set sets p = q.
func (p *Point) Set(q *Point) *Point { *p = *q; return p }

// Negate sets p = -q: (x, y) becomes (-x, y).
func (p *Point) Negate(q *Point) *Point {
	p.X.Negate(&q.X)
	p.Y = q.Y
	p.Z = q.Z
	p.T.Negate(&q.T)
	return p
}

// Add sets p = q + r (8 multiplications).
func (p *Point) Add(q, r *Point) *Point {
	var c projCached
	c.from(r)
	return p.addCached(q, &c)
}

// Sub sets p = q - r.
func (p *Point) Sub(q, r *Point) *Point {
	var c projCached
	c.from(r)
	c.neg()
	return p.addCached(q, &c)
}

// Double sets p = 2q (4 multiplications and 4 squarings).
func (p *Point) Double(q *Point) *Point {
	var a, b, c, h, e, g, f, t field.Element
	a.Square(&q.X)
	b.Square(&q.Y)
	c.Square(&q.Z)
	c.Add(&c, &c)
	h.Add(&a, &b)
	t.Add(&q.X, &q.Y)
	t.Square(&t)
	e.Sub(&h, &t)
	g.Sub(&a, &b)
	f.Add(&c, &g)
	p.X.Mul(&e, &f)
	p.Y.Mul(&g, &h)
	p.T.Mul(&e, &h)
	p.Z.Mul(&f, &g)
	return p
}

// MultByCofactor sets p = 8q.
func (p *Point) MultByCofactor(q *Point) *Point {
	p.Double(q)
	p.Double(p)
	return p.Double(p)
}

// IsSmallOrder returns 1 if 8p is the identity, that is if p is one of
// the eight points of the torsion subgroup.
func (p *Point) IsSmallOrder() int {
	var e Point
	e.MultByCofactor(p)
	return e.IsIdentity()
}

// projCached is (Y+X, Y-X, Z, 2dT), the form a point takes as the right
// operand of an addition.
type projCached struct {
	YplusX, YminusX, Z, T2d field.Element
}

func (c *projCached) from(p *Point) {
	c.YplusX.Add(&p.Y, &p.X)
	c.YminusX.Sub(&p.Y, &p.X)
	c.Z = p.Z
	c.T2d.Mul(&p.T, &d2)
}

func (c *projCached) neg() {
	c.YplusX, c.YminusX = c.YminusX, c.YplusX
	c.T2d.Negate(&c.T2d)
}

// addCached is add-2008-hwcd-3 for a = -1.
func (p *Point) addCached(q *Point, c *projCached) *Point {
	var a, b, cc, dd, e, f, g, h field.Element
	a.Sub(&q.Y, &q.X)
	a.Mul(&a, &c.YminusX)
	b.Add(&q.Y, &q.X)
	b.Mul(&b, &c.YplusX)
	cc.Mul(&q.T, &c.T2d)
	dd.Mul(&q.Z, &c.Z)
	dd.Add(&dd, &dd)
	e.Sub(&b, &a)
	f.Sub(&dd, &cc)
	g.Add(&dd, &cc)
	h.Add(&b, &a)
	p.X.Mul(&e, &f)
	p.Y.Mul(&g, &h)
	p.T.Mul(&e, &h)
	p.Z.Mul(&f, &g)
	return p
}

// affineCached is (y+x, y-x, 2dxy) for a point with Z = 1, which saves
// one multiplication per addition. The fixed-base tables use it.
type affineCached struct {
	YplusX, YminusX, T2d field.Element
}

func (c *affineCached) from(p *Point) {
	var zinv, x, y field.Element
	zinv.Invert(&p.Z)
	x.Mul(&p.X, &zinv)
	y.Mul(&p.Y, &zinv)
	c.YplusX.Add(&y, &x)
	c.YminusX.Sub(&y, &x)
	c.T2d.Mul(&x, &y)
	c.T2d.Mul(&c.T2d, &d2)
}

func (p *Point) addAffine(q *Point, c *affineCached) *Point {
	var a, b, cc, dd, e, f, g, h field.Element
	a.Sub(&q.Y, &q.X)
	a.Mul(&a, &c.YminusX)
	b.Add(&q.Y, &q.X)
	b.Mul(&b, &c.YplusX)
	cc.Mul(&q.T, &c.T2d)
	dd.Add(&q.Z, &q.Z)
	e.Sub(&b, &a)
	f.Sub(&dd, &cc)
	g.Add(&dd, &cc)
	h.Add(&b, &a)
	p.X.Mul(&e, &f)
	p.Y.Mul(&g, &h)
	p.T.Mul(&e, &h)
	p.Z.Mul(&f, &g)
	return p
}

func (p *Point) subAffine(q *Point, c *affineCached) *Point {
	n := affineCached{YplusX: c.YminusX, YminusX: c.YplusX}
	n.T2d.Negate(&c.T2d)
	return p.addAffine(q, &n)
}

// MontgomeryU returns the u-coordinate of the birationally equivalent
// point on Curve25519, u = (1 + y) / (1 - y) = (Z + Y) / (Z - Y). The
// identity maps to u = 0.
func (p *Point) MontgomeryU() [32]byte {
	var n, den field.Element
	n.Add(&p.Z, &p.Y)
	den.Sub(&p.Z, &p.Y)
	den.Invert(&den)
	n.Mul(&n, &den)
	return n.Bytes()
}
