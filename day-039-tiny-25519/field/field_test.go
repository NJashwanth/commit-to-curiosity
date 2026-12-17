package field

import (
	"bytes"
	"math/big"
	"math/rand/v2"
	"testing"
)

var bigP = new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 255), big.NewInt(19))

func toBig(v *Element) *big.Int {
	b := v.Bytes()
	r := make([]byte, 32)
	for i := range b {
		r[31-i] = b[i]
	}
	return new(big.Int).SetBytes(r)
}

func fromBig(x *big.Int) Element {
	b := x.FillBytes(make([]byte, 32))
	for i, j := 0, 31; i < j; i, j = i+1, j-1 {
		b[i], b[j] = b[j], b[i]
	}
	var v Element
	v.SetBytes(b)
	return v
}

// randElement returns elements that stress the edges: zero, one, p-1, p+k
// (non-canonical), all-ones limbs and plain random values.
func randElement(r *rand.Rand) Element {
	switch r.IntN(8) {
	case 0:
		return Element{}
	case 1:
		return feOne
	case 2:
		return fromBig(new(big.Int).Sub(bigP, big.NewInt(1)))
	case 3: // non-canonical: p + small
		var b [32]byte
		b[0] = byte(0xed + r.IntN(18))
		for i := 1; i < 31; i++ {
			b[i] = 0xff
		}
		b[31] = 0x7f
		var v Element
		v.SetBytes(b[:])
		return v
	case 4: // limbs just over 51 bits, as after an Add
		return Element{mask51 + uint64(r.IntN(1<<12)), mask51, mask51 + 7, mask51, mask51 + uint64(r.IntN(1<<12))}
	default:
		var b [32]byte
		for i := range b {
			b[i] = byte(r.Uint32())
		}
		var v Element
		v.SetBytes(b[:])
		return v
	}
}

func TestArithmeticMatchesBigInt(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 20000; i++ {
		a, b := randElement(r), randElement(r)
		A, B := toBig(&a), toBig(&b)
		mod := func(x *big.Int) *big.Int { return x.Mod(x, bigP) }
		var got Element
		check := func(op string, want *big.Int) {
			t.Helper()
			if toBig(&got).Cmp(mod(want)) != 0 {
				t.Fatalf("%s mismatch: a=%v b=%v got=%v want=%v", op, A, B, toBig(&got), want)
			}
		}
		got.Add(&a, &b)
		check("add", new(big.Int).Add(A, B))
		got.Sub(&a, &b)
		check("sub", new(big.Int).Sub(A, B))
		got.Negate(&a)
		check("neg", new(big.Int).Neg(A))
		got.Mul(&a, &b)
		check("mul", new(big.Int).Mul(A, B))
		got.Square(&a)
		check("square", new(big.Int).Mul(A, A))
		got.Mul32(&a, 121666)
		check("mul32", new(big.Int).Mul(A, big.NewInt(121666)))
		if i%20 == 0 {
			got.Invert(&a)
			want := new(big.Int).ModInverse(A, bigP)
			if want == nil {
				want = big.NewInt(0)
			}
			check("invert", want)
			got.Pow22523(&a)
			e := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 252), big.NewInt(3))
			check("pow22523", new(big.Int).Exp(A, e, bigP))
		}
	}
}

func TestChainedOpsStayInRange(t *testing.T) {
	// Long chains of additions feeding multiplications must not overflow
	// the 128-bit accumulators.
	r := rand.New(rand.NewPCG(3, 4))
	a := randElement(r)
	A := toBig(&a)
	for i := 0; i < 1000; i++ {
		var s Element
		s.Add(&a, &a)
		s.Add(&s, &a)
		s.Sub(&s, &a)
		a.Mul(&s, &s)
		A.Mul(A, big.NewInt(2))
		A.Mul(A, A).Mod(A, bigP)
		if toBig(&a).Cmp(A) != 0 {
			t.Fatalf("step %d diverged", i)
		}
	}
}

func TestBytesRoundTripAndCanonical(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for i := 0; i < 2000; i++ {
		var b [32]byte
		for j := range b {
			b[j] = byte(r.Uint32())
		}
		b[31] &= 0x7f
		var v Element
		v.SetBytes(b[:])
		x := new(big.Int).SetBytes(reverse(b[:]))
		canon := x.Cmp(bigP) < 0
		if IsCanonical(b[:]) != canon {
			t.Fatalf("IsCanonical wrong for %x", b)
		}
		out := v.Bytes()
		if canon && !bytes.Equal(out[:], b[:]) {
			t.Fatalf("round trip %x -> %x", b, out)
		}
	}
	// p itself is the smallest non-canonical encoding.
	p := bigP.FillBytes(make([]byte, 32))
	p = reverse(p)
	if IsCanonical(p) {
		t.Fatal("p must not be canonical")
	}
	var v Element
	v.SetBytes(p)
	if v.IsZero() != 1 {
		t.Fatal("p must decode to 0")
	}
	if _, err := v.SetBytes(make([]byte, 31)); err == nil {
		t.Fatal("short input accepted")
	}
	if IsCanonical(make([]byte, 5)) {
		t.Fatal("short input canonical")
	}
	// The high bit is ignored.
	hi := make([]byte, 32)
	hi[0], hi[31] = 9, 0x80
	v.SetBytes(hi)
	if toBig(&v).Int64() != 9 || !IsCanonical(hi) {
		t.Fatal("top bit not ignored")
	}
}

func reverse(b []byte) []byte {
	r := make([]byte, len(b))
	for i := range b {
		r[len(b)-1-i] = b[i]
	}
	return r
}

func TestSqrtRatio(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	squares, nonsq := 0, 0
	for i := 0; i < 2000; i++ {
		u, v := randElement(r), randElement(r)
		var x Element
		_, ok := x.SqrtRatio(&u, &v)
		U, V := toBig(&u), toBig(&v)
		var want bool
		if V.Sign() == 0 {
			want = U.Sign() == 0
		} else {
			q := new(big.Int).Mul(U, new(big.Int).ModInverse(V, bigP))
			q.Mod(q, bigP)
			want = q.Sign() == 0 || big.Jacobi(q, bigP) == 1
		}
		if (ok == 1) != want {
			t.Fatalf("SqrtRatio ok=%d want %v for u=%v v=%v", ok, want, U, V)
		}
		if ok == 1 {
			squares++
			var chk Element
			chk.Square(&x)
			chk.Mul(&chk, &v)
			if V.Sign() != 0 && chk.Equal(&u) != 1 {
				t.Fatal("root does not square back")
			}
			if x.IsNegative() != 0 {
				t.Fatal("root must be the even one")
			}
		} else {
			nonsq++
		}
	}
	if squares < 500 || nonsq < 500 {
		t.Fatalf("poor mix: %d squares, %d non-squares", squares, nonsq)
	}
	var m1, i2 Element
	i := SqrtM1()
	i2.Square(&i)
	m1.Negate(&feOne)
	if i2.Equal(&m1) != 1 {
		t.Fatal("SqrtM1 squared is not -1")
	}
}

func TestSelectSwapHelpers(t *testing.T) {
	a, b := FromUint64(5), FromUint64(1<<60)
	var s Element
	if s.Select(&a, &b, 1); s.Equal(&a) != 1 {
		t.Fatal("select 1")
	}
	if s.Select(&a, &b, 0); s.Equal(&b) != 1 {
		t.Fatal("select 0")
	}
	x, y := a, b
	x.Swap(&y, 0)
	if x.Equal(&a) != 1 || y.Equal(&b) != 1 {
		t.Fatal("swap 0")
	}
	x.Swap(&y, 1)
	if x.Equal(&b) != 1 || y.Equal(&a) != 1 {
		t.Fatal("swap 1")
	}
	var c Element
	c.Set(&a)
	one, zero := One(), Zero()
	if c.Equal(&a) != 1 || one.Equal(&feOne) != 1 || zero.IsZero() != 1 {
		t.Fatal("set/one/zero")
	}
	f := FromLimbs(1, 2, 3, 4, 5)
	if toBig(&f).Cmp(new(big.Int).SetBits(nil)) == 0 {
		t.Fatal("FromLimbs")
	}
	var n Element
	n.Abs(&a) // 5 is odd: |5| = -5
	var want Element
	want.Negate(&a)
	if n.Equal(&want) != 1 {
		t.Fatal("abs of odd")
	}
}

func BenchmarkMul(b *testing.B) {
	x := FromUint64(123456789)
	y := FromUint64(987654321)
	for i := 0; i < b.N; i++ {
		x.Mul(&x, &y)
	}
}

func BenchmarkSquare(b *testing.B) {
	x := FromUint64(123456789)
	for i := 0; i < b.N; i++ {
		x.Square(&x)
	}
}

func BenchmarkInvert(b *testing.B) {
	x := FromUint64(123456789)
	for i := 0; i < b.N; i++ {
		x.Invert(&x)
	}
}
