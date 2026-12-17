package edwards

import (
	"math/big"
	"math/rand/v2"
	"testing"

	"tiny25519/field"
	"tiny25519/scalar"
)

// A slow, independent affine reference in math/big.
var (
	bp    = new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 255), big.NewInt(19))
	bd    = func() *big.Int { x := big.NewInt(-121665); x.Mul(x, new(big.Int).ModInverse(big.NewInt(121666), bp)); return x.Mod(x, bp) }()
	bL, _ = new(big.Int).SetString("7237005577332262213973186563042994240857116359379907606001950938285454250989", 10)
)

type ref struct{ x, y *big.Int }

func refAdd(a, b ref) ref {
	// x3 = (x1 y2 + y1 x2) / (1 + d x1 x2 y1 y2), y3 = (y1 y2 + x1 x2) / (1 - d x1 x2 y1 y2)
	m := func(xs ...*big.Int) *big.Int {
		r := big.NewInt(1)
		for _, x := range xs {
			r.Mul(r, x)
		}
		return r.Mod(r, bp)
	}
	t := m(bd, a.x, b.x, a.y, b.y)
	nx := new(big.Int).Add(m(a.x, b.y), m(a.y, b.x))
	ny := new(big.Int).Add(m(a.y, b.y), m(a.x, b.x))
	dx := new(big.Int).Add(big.NewInt(1), t)
	dy := new(big.Int).Sub(big.NewInt(1), t)
	dy.Mod(dy, bp)
	x3 := nx.Mul(nx, new(big.Int).ModInverse(dx, bp))
	y3 := ny.Mul(ny, new(big.Int).ModInverse(dy, bp))
	return ref{x3.Mod(x3, bp), y3.Mod(y3, bp)}
}

func refMul(k *big.Int, p ref) ref {
	acc := ref{big.NewInt(0), big.NewInt(1)}
	for i := k.BitLen() - 1; i >= 0; i-- {
		acc = refAdd(acc, acc)
		if k.Bit(i) == 1 {
			acc = refAdd(acc, p)
		}
	}
	return acc
}

func feBig(v *field.Element) *big.Int {
	b := v.Bytes()
	r := make([]byte, 32)
	for i := range b {
		r[31-i] = b[i]
	}
	return new(big.Int).SetBytes(r)
}

func toRef(p *Point) ref {
	var zi, x, y field.Element
	zi.Invert(&p.Z)
	x.Mul(&p.X, &zi)
	y.Mul(&p.Y, &zi)
	return ref{feBig(&x), feBig(&y)}
}

func eqRef(a, b ref) bool { return a.x.Cmp(b.x) == 0 && a.y.Cmp(b.y) == 0 }

func scalarBig(s *scalar.Scalar) *big.Int {
	b := s.Bytes()
	r := make([]byte, 32)
	for i := range b {
		r[31-i] = b[i]
	}
	return new(big.Int).SetBytes(r)
}

func randScalar(r *rand.Rand) scalar.Scalar {
	var b [64]byte
	for i := range b {
		b[i] = byte(r.Uint32())
	}
	var s scalar.Scalar
	s.SetUniformBytes(b[:])
	return s
}

func TestGenerator(t *testing.T) {
	g := Generator()
	r := toRef(&g)
	want := new(big.Int).Mul(big.NewInt(4), new(big.Int).ModInverse(big.NewInt(5), bp))
	want.Mod(want, bp)
	if r.y.Cmp(want) != 0 || r.x.Bit(0) != 0 {
		t.Fatal("generator is not (x even, 4/5)")
	}
	if g.Bytes() != generatorBytes {
		t.Fatal("generator encoding")
	}
	// L*B = identity, and B is not small order.
	if !eqRef(refMul(bL, r), ref{big.NewInt(0), big.NewInt(1)}) || g.IsTorsionFree() != 1 || g.IsSmallOrder() != 0 {
		t.Fatal("generator order")
	}
	u := g.MontgomeryU()
	if u[0] != 9 {
		t.Fatalf("B maps to u=%x, want 9", u)
	}
	dd := D()
	if feBig(&dd).Cmp(bd) != 0 {
		t.Fatal("d")
	}
}

func TestGroupLawAgainstReference(t *testing.T) {
	r := rand.New(rand.NewPCG(41, 42))
	g := Generator()
	for i := 0; i < 300; i++ {
		a, b := randScalar(r), randScalar(r)
		var P, Q Point
		P.ScalarBaseMult(&a)
		Q.ScalarBaseMult(&b)
		rp, rq := toRef(&P), toRef(&Q)
		if i < 40 && !eqRef(rp, refMul(scalarBig(&a), toRef(&g))) {
			t.Fatal("ScalarBaseMult vs reference")
		}
		var s Point
		if s.Add(&P, &Q); !eqRef(toRef(&s), refAdd(rp, rq)) {
			t.Fatal("add")
		}
		if s.Double(&P); !eqRef(toRef(&s), refAdd(rp, rp)) {
			t.Fatal("double")
		}
		if s.Add(&P, &P); !eqRef(toRef(&s), refAdd(rp, rp)) {
			t.Fatal("add to itself (completeness)")
		}
		var nq Point
		nq.Negate(&Q)
		if s.Sub(&P, &Q); s.Equal(new(Point).Add(&P, &nq)) != 1 {
			t.Fatal("sub")
		}
		if s.Sub(&P, &P); s.IsIdentity() != 1 {
			t.Fatal("P - P")
		}
		// Decoding round trip.
		enc := P.Bytes()
		var dec Point
		if _, err := dec.SetBytes(enc[:], Strict); err != nil || dec.Equal(&P) != 1 {
			t.Fatal("round trip")
		}
		var c Point
		c.Set(&P)
		if c.Equal(&P) != 1 {
			t.Fatal("set")
		}
	}
}

func TestScalarMultPaths(t *testing.T) {
	r := rand.New(rand.NewPCG(43, 44))
	g := Generator()
	var zero scalar.Scalar
	for i := 0; i < 200; i++ {
		a, b := randScalar(r), randScalar(r)
		var A Point
		sa := randScalar(r)
		A.ScalarBaseMult(&sa)
		var p1, p2, p3, t1, t2 Point
		p1.ScalarBaseMult(&a)
		p2.ScalarMult(&a, &g)
		p3.VarTimeDoubleScalarBaseMult(&zero, &A, &a)
		if p1.Equal(&p2) != 1 || p1.Equal(&p3) != 1 {
			t.Fatal("base mult paths disagree")
		}
		// a*A + b*B three ways.
		p1.VarTimeDoubleScalarBaseMult(&a, &A, &b)
		t1.ScalarMult(&a, &A)
		t2.ScalarBaseMult(&b)
		p2.Add(&t1, &t2)
		p3.VarTimeMultiScalarMult([]scalar.Scalar{a, b}, []Point{A, g})
		if p1.Equal(&p2) != 1 || p1.Equal(&p3) != 1 {
			t.Fatal("double scalar paths disagree")
		}
		if i < 20 && !eqRef(toRef(&t1), refMul(scalarBig(&a), toRef(&A))) {
			t.Fatal("ScalarMult vs reference")
		}
	}
	var e Point
	e.VarTimeDoubleScalarBaseMult(&zero, &g, &zero)
	if e.IsIdentity() != 1 {
		t.Fatal("0*A + 0*B")
	}
	e.VarTimeMultiScalarMult(nil, nil)
	if e.IsIdentity() != 1 {
		t.Fatal("empty multi")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("length mismatch must panic")
		}
	}()
	e.VarTimeMultiScalarMult([]scalar.Scalar{zero}, nil)
}

// TorsionPoints finds the eight points of the torsion subgroup.
func TestTorsion(t *testing.T) {
	tors := TorsionPoints()
	seen := map[[32]byte]bool{}
	for i, p := range tors {
		if p.IsSmallOrder() != 1 {
			t.Fatalf("torsion point %d is not small order", i)
		}
		seen[p.Bytes()] = true
		// Order of point i is the order of i in Z/8.
		var q Point
		q.Set(&p)
		ord := 1
		for q.IsIdentity() != 1 {
			q.Add(&q, &p)
			ord++
		}
		wantOrd := 8 / gcd(i, 8)
		if ord != wantOrd {
			t.Fatalf("point %d has order %d, want %d", i, ord, wantOrd)
		}
	}
	if len(seen) != 8 {
		t.Fatal("torsion points not distinct")
	}
	g := Generator()
	var mixed Point
	mixed.Add(&g, &tors[1])
	if mixed.IsTorsionFree() != 0 || mixed.IsSmallOrder() != 0 {
		t.Fatal("mixed-order point")
	}
}

func gcd(a, b int) int {
	if a == 0 {
		return b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func TestDecoding(t *testing.T) {
	r := rand.New(rand.NewPCG(45, 46))
	on := 0
	for i := 0; i < 2000; i++ {
		var b [32]byte
		for j := range b {
			b[j] = byte(r.Uint32())
		}
		y := new(big.Int).SetBytes(rev(b[:]))
		y.SetBit(y, 255, 0)
		y.Mod(y, bp)
		// on curve iff (y^2 - 1)/(d y^2 + 1) is a square
		y2 := new(big.Int).Mul(y, y)
		u := new(big.Int).Sub(y2, big.NewInt(1))
		v := new(big.Int).Add(new(big.Int).Mul(bd, y2), big.NewInt(1))
		q := u.Mul(u, new(big.Int).ModInverse(v.Mod(v, bp), bp))
		q.Mod(q, bp)
		want := q.Sign() == 0 || big.Jacobi(q, bp) == 1
		var p Point
		_, err := p.SetBytes(b[:], Lenient)
		if (err == nil) != want {
			t.Fatalf("decode %x: err=%v want on-curve=%v", b, err, want)
		}
		if err == nil {
			on++
			if !p.onCurve() {
				t.Fatal("decoded point not on curve")
			}
			if p.Bytes() != b {
				t.Fatal("canonical random encoding must round trip")
			}
		}
	}
	if on < 800 {
		t.Fatalf("only %d of 2000 random encodings were points", on)
	}
	var p Point
	if _, err := p.SetBytes(make([]byte, 31), Lenient); err != ErrLength {
		t.Fatal("length")
	}
	// Non-canonical identity: y = p + 1.
	nc := NonCanonicalIdentity()
	if _, err := p.SetBytes(nc[:], Strict); err != ErrNonCanonical {
		t.Fatal("strict must reject y >= p")
	}
	if _, err := p.SetBytes(nc[:], Lenient); err != nil || p.IsIdentity() != 1 {
		t.Fatal("lenient must accept y = p + 1 as the identity")
	}
	// Negative zero: the identity with the sign bit set.
	nz := [32]byte{1}
	nz[31] = 0x80
	if _, err := p.SetBytes(nz[:], Strict); err != ErrNegativeZero {
		t.Fatal("strict must reject negative zero")
	}
	if _, err := p.SetBytes(nz[:], Lenient); err != nil || p.IsIdentity() != 1 {
		t.Fatal("lenient must accept negative zero")
	}
}

func (p *Point) onCurve() bool {
	r := toRef(p)
	x2 := new(big.Int).Mul(r.x, r.x)
	y2 := new(big.Int).Mul(r.y, r.y)
	lhs := new(big.Int).Sub(y2, x2)
	rhs := new(big.Int).Mul(bd, x2)
	rhs.Mul(rhs, y2).Add(rhs, big.NewInt(1))
	return lhs.Mod(lhs, bp).Cmp(rhs.Mod(rhs, bp)) == 0
}

func rev(b []byte) []byte {
	r := make([]byte, len(b))
	for i := range b {
		r[len(b)-1-i] = b[i]
	}
	return r
}

func BenchmarkScalarBaseMult(b *testing.B) {
	s := randScalar(rand.New(rand.NewPCG(1, 1)))
	var p Point
	for i := 0; i < b.N; i++ {
		p.ScalarBaseMult(&s)
	}
}

func BenchmarkScalarMult(b *testing.B) {
	s := randScalar(rand.New(rand.NewPCG(1, 1)))
	g := Generator()
	var p Point
	for i := 0; i < b.N; i++ {
		p.ScalarMult(&s, &g)
	}
}

func BenchmarkVarTimeDoubleScalarBaseMult(b *testing.B) {
	r := rand.New(rand.NewPCG(1, 1))
	s1, s2 := randScalar(r), randScalar(r)
	g := Generator()
	var p Point
	for i := 0; i < b.N; i++ {
		p.VarTimeDoubleScalarBaseMult(&s1, &g, &s2)
	}
}
