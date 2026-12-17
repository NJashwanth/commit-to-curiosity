package scalar

import (
	"math/big"
	"math/rand/v2"
	"testing"
)

var bigL, _ = new(big.Int).SetString("7237005577332262213973186563042994240857116359379907606001950938285454250989", 10)

func le2big(b []byte) *big.Int {
	r := make([]byte, len(b))
	for i := range b {
		r[len(b)-1-i] = b[i]
	}
	return new(big.Int).SetBytes(r)
}

func toBig(s *Scalar) *big.Int { b := s.Bytes(); return le2big(b[:]) }

func randScalar(r *rand.Rand) Scalar {
	var b [64]byte
	for i := range b {
		b[i] = byte(r.Uint32())
	}
	var s Scalar
	s.SetUniformBytes(b[:])
	return s
}

func TestConstants(t *testing.T) {
	o := Order()
	if le2big(o[:]).Cmp(bigL) != 0 {
		t.Fatal("order constant")
	}
	m := new(big.Int).Div(new(big.Int).Lsh(big.NewInt(1), 512), bigL)
	var mb [40]byte
	for i, v := range mu {
		for j := 0; j < 8; j++ {
			mb[i*8+j] = byte(v >> (8 * j))
		}
	}
	if le2big(mb[:]).Cmp(m) != 0 {
		t.Fatal("mu constant")
	}
}

func TestReduceWideMatchesBigInt(t *testing.T) {
	r := rand.New(rand.NewPCG(31, 32))
	edge := []*big.Int{
		big.NewInt(0), new(big.Int).Set(bigL), new(big.Int).Sub(bigL, big.NewInt(1)),
		new(big.Int).Mul(bigL, bigL), new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 512), big.NewInt(1)),
		new(big.Int).Lsh(bigL, 259),
	}
	for i := 0; i < 50000; i++ {
		var b [64]byte
		var x *big.Int
		if i < len(edge) {
			x = edge[i]
			xb := x.FillBytes(make([]byte, 64))
			for j := range xb {
				b[63-j] = xb[j]
			}
		} else {
			for j := range b {
				b[j] = byte(r.Uint32())
			}
			if i%3 == 0 { // multiples of L plus a little
				m := new(big.Int).Mul(bigL, big.NewInt(r.Int64()))
				m.Add(m, big.NewInt(int64(r.IntN(3))-1))
				if m.Sign() < 0 {
					m.SetInt64(0)
				}
				xb := m.FillBytes(make([]byte, 64))
				for j := range xb {
					b[63-j] = xb[j]
				}
			}
			x = le2big(b[:])
		}
		var s Scalar
		s.SetUniformBytes(b[:])
		if toBig(&s).Cmp(new(big.Int).Mod(x, bigL)) != 0 {
			t.Fatalf("reduce mismatch for %x", b)
		}
	}
}

func TestArithmetic(t *testing.T) {
	r := rand.New(rand.NewPCG(33, 34))
	for i := 0; i < 20000; i++ {
		a, b, c := randScalar(r), randScalar(r), randScalar(r)
		A, B, C := toBig(&a), toBig(&b), toBig(&c)
		var s Scalar
		s.MulAdd(&a, &b, &c)
		want := new(big.Int).Mul(A, B)
		want.Add(want, C).Mod(want, bigL)
		if toBig(&s).Cmp(want) != 0 {
			t.Fatal("muladd")
		}
		s.Mul(&a, &b)
		if toBig(&s).Cmp(new(big.Int).Mod(new(big.Int).Mul(A, B), bigL)) != 0 {
			t.Fatal("mul")
		}
		s.Add(&a, &b)
		if toBig(&s).Cmp(new(big.Int).Mod(new(big.Int).Add(A, B), bigL)) != 0 {
			t.Fatal("add")
		}
		s.Negate(&a)
		if toBig(&s).Cmp(new(big.Int).Mod(new(big.Int).Neg(A), bigL)) != 0 {
			t.Fatal("negate")
		}
	}
	var z, n Scalar
	if n.Negate(&z); !n.Equal(&z) {
		t.Fatal("-0 != 0")
	}
}

func TestCanonical(t *testing.T) {
	o := Order()
	if IsCanonical(o[:]) {
		t.Fatal("L is not canonical")
	}
	o[0]--
	if !IsCanonical(o[:]) {
		t.Fatal("L-1 is canonical")
	}
	var s Scalar
	if _, err := s.SetCanonicalBytes(make([]byte, 3)); err == nil {
		t.Fatal("short")
	}
	if _, err := s.SetUniformBytes(make([]byte, 3)); err == nil {
		t.Fatal("short uniform")
	}
	if _, err := s.SetBytesModOrder(make([]byte, 3)); err == nil {
		t.Fatal("short modorder")
	}
	ff := make([]byte, 32)
	for i := range ff {
		ff[i] = 0xff
	}
	s.SetBytesModOrder(ff)
	if toBig(&s).Cmp(new(big.Int).Mod(le2big(ff), bigL)) != 0 {
		t.Fatal("modorder")
	}
}

func TestRadix16AndNAF(t *testing.T) {
	r := rand.New(rand.NewPCG(35, 36))
	for i := 0; i < 5000; i++ {
		s := randScalar(r)
		if i == 0 {
			s = Scalar{}
		}
		if i == 1 {
			o := Order()
			o[0]--
			s.SetCanonicalBytes(o[:])
		}
		want := toBig(&s)
		d := s.SignedRadix16()
		sum := new(big.Int)
		for j := 63; j >= 0; j-- {
			if d[j] < -8 || d[j] > 8 {
				t.Fatalf("digit %d out of range", d[j])
			}
			sum.Lsh(sum, 4).Add(sum, big.NewInt(int64(d[j])))
		}
		if sum.Cmp(want) != 0 {
			t.Fatal("radix16 sum")
		}
		for _, w := range []uint{2, 5, 8} {
			naf := s.NAF(w)
			sum := new(big.Int)
			last := -1000
			for j := 255; j >= 0; j-- {
				sum.Lsh(sum, 1).Add(sum, big.NewInt(int64(naf[j])))
				if naf[j] != 0 {
					if naf[j]%2 == 0 || int(naf[j]) >= 1<<(w-1) || int(naf[j]) <= -(1<<(w-1)) {
						t.Fatalf("bad NAF digit %d", naf[j])
					}
					if last-j < int(w) && last != -1000 {
						t.Fatal("NAF digits too close")
					}
					last = j
				}
			}
			if sum.Cmp(want) != 0 {
				t.Fatalf("NAF w=%d sum", w)
			}
		}
		if s.Bit(0) != int(want.Bit(0)) || s.Bit(200) != int(want.Bit(200)) {
			t.Fatal("bit")
		}
	}
}
