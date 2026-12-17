// Package scalar implements arithmetic modulo the order of the edwards25519
// prime-order subgroup, L = 2^252 + 27742317777372353535851937790883648493.
//
// A Scalar is four little-endian 64-bit limbs, always fully reduced. Wide
// values are brought down with Barrett reduction: with mu = floor(2^512/L),
// q = floor(x*mu / 2^512) is floor(x/L) or one less, so x - q*L needs at
// most one conditional subtraction. Nothing branches on secret values.
package scalar

import (
	"encoding/binary"
	"errors"
	"math/bits"
)

// Scalar is an integer modulo L. The zero value is 0.
type Scalar struct{ l [4]uint64 }

var (
	order = [4]uint64{0x5812631a5cf5d3ed, 0x14def9dea2f79cd6, 0, 0x1000000000000000}
	mu    = [5]uint64{0xed9ce5a30a2c131b, 0x2106215d086329a7, 0xffffffffffffffeb, 0xffffffffffffffff, 0xf}
)

// Order returns L as 32 little-endian bytes.
func Order() [32]byte {
	var b [32]byte
	for i, v := range order {
		binary.LittleEndian.PutUint64(b[i*8:], v)
	}
	return b
}

// FromUint64 returns x mod L.
func FromUint64(x uint64) Scalar { return Scalar{[4]uint64{x}} }

// SetCanonicalBytes decodes 32 little-endian bytes and fails unless the
// value is below L. Ed25519 verification uses this on S: accepting S + L
// would make signatures malleable.
func (s *Scalar) SetCanonicalBytes(b []byte) (*Scalar, error) {
	if len(b) != 32 {
		return nil, errors.New("scalar: must be 32 bytes")
	}
	var x [4]uint64
	for i := range x {
		x[i] = binary.LittleEndian.Uint64(b[i*8:])
	}
	if !lessThanL(x) {
		return nil, errors.New("scalar: not canonical (S >= L)")
	}
	s.l = x
	return s, nil
}

// IsCanonical reports whether 32 little-endian bytes encode a value below L.
func IsCanonical(b []byte) bool {
	var s Scalar
	_, err := s.SetCanonicalBytes(b)
	return err == nil
}

func lessThanL(x [4]uint64) bool {
	var borrow uint64
	for i := 0; i < 4; i++ {
		_, borrow = bits.Sub64(x[i], order[i], borrow)
	}
	return borrow == 1
}

// SetBytesModOrder decodes 32 little-endian bytes and reduces mod L.
func (s *Scalar) SetBytesModOrder(b []byte) (*Scalar, error) {
	if len(b) != 32 {
		return nil, errors.New("scalar: must be 32 bytes")
	}
	var w [8]uint64
	for i := 0; i < 4; i++ {
		w[i] = binary.LittleEndian.Uint64(b[i*8:])
	}
	s.l = reduceWide(w)
	return s, nil
}

// SetUniformBytes reduces a 64-byte little-endian value (a SHA-512 output)
// mod L.
func (s *Scalar) SetUniformBytes(b []byte) (*Scalar, error) {
	if len(b) != 64 {
		return nil, errors.New("scalar: uniform input must be 64 bytes")
	}
	var w [8]uint64
	for i := range w {
		w[i] = binary.LittleEndian.Uint64(b[i*8:])
	}
	s.l = reduceWide(w)
	return s, nil
}

// Bytes returns the 32-byte little-endian encoding.
func (s *Scalar) Bytes() [32]byte {
	var b [32]byte
	for i, v := range s.l {
		binary.LittleEndian.PutUint64(b[i*8:], v)
	}
	return b
}

// MulAdd sets s = a*b + c (mod L) and returns s.
func (s *Scalar) MulAdd(a, b, c *Scalar) *Scalar {
	var w [8]uint64
	for i := 0; i < 4; i++ {
		var carry uint64
		for j := 0; j < 4; j++ {
			hi, lo := bits.Mul64(a.l[i], b.l[j])
			var cc uint64
			lo, cc = bits.Add64(lo, w[i+j], 0)
			hi += cc
			lo, cc = bits.Add64(lo, carry, 0)
			hi += cc
			w[i+j] = lo
			carry = hi
		}
		w[i+4] = carry
	}
	var carry uint64
	for i := 0; i < 8; i++ {
		var add uint64
		if i < 4 {
			add = c.l[i]
		}
		w[i], carry = bits.Add64(w[i], add, carry)
	}
	s.l = reduceWide(w)
	return s
}

// Mul sets s = a*b (mod L).
func (s *Scalar) Mul(a, b *Scalar) *Scalar {
	var z Scalar
	return s.MulAdd(a, b, &z)
}

// Add sets s = a+b (mod L).
func (s *Scalar) Add(a, b *Scalar) *Scalar {
	one := FromUint64(1)
	return s.MulAdd(a, &one, b)
}

// Negate sets s = -a (mod L).
func (s *Scalar) Negate(a *Scalar) *Scalar {
	// L - a, then reduce so that -0 is 0.
	var w [8]uint64
	var borrow uint64
	for i := 0; i < 4; i++ {
		w[i], borrow = bits.Sub64(order[i], a.l[i], borrow)
	}
	s.l = reduceWide(w)
	return s
}

// Equal reports whether s == t.
func (s *Scalar) Equal(t *Scalar) bool { return s.l == t.l }

// reduceWide returns x mod L for a 512-bit x.
func reduceWide(x [8]uint64) [4]uint64 {
	// q = floor(x * mu / 2^512): the top limbs of a 13-limb product.
	var p [13]uint64
	for i := 0; i < 8; i++ {
		var carry uint64
		for j := 0; j < 5; j++ {
			hi, lo := bits.Mul64(x[i], mu[j])
			var c uint64
			lo, c = bits.Add64(lo, p[i+j], 0)
			hi += c
			lo, c = bits.Add64(lo, carry, 0)
			hi += c
			p[i+j] = lo
			carry = hi
		}
		p[i+5] = carry
	}
	q := p[8:13]

	// r = x - q*L, computed mod 2^320 because 0 <= r < 2L < 2^320.
	var ql [5]uint64
	for i := 0; i < 5; i++ {
		var carry uint64
		for j := 0; j < 4 && i+j < 5; j++ {
			hi, lo := bits.Mul64(q[i], order[j])
			var c uint64
			lo, c = bits.Add64(lo, ql[i+j], 0)
			hi += c
			lo, c = bits.Add64(lo, carry, 0)
			hi += c
			ql[i+j] = lo
			carry = hi
		}
		if i+4 < 5 {
			ql[i+4] += carry
		}
	}
	var r [5]uint64
	var borrow uint64
	for i := 0; i < 5; i++ {
		r[i], borrow = bits.Sub64(x[i], ql[i], borrow)
	}

	// One masked subtraction of L if r >= L.
	var t [5]uint64
	borrow = 0
	for i := 0; i < 5; i++ {
		var o uint64
		if i < 4 {
			o = order[i]
		}
		t[i], borrow = bits.Sub64(r[i], o, borrow)
	}
	keep := -borrow // all ones if r < L
	var out [4]uint64
	for i := 0; i < 4; i++ {
		out[i] = (keep & r[i]) | (^keep & t[i])
	}
	return out
}

// Bit returns bit i of s.
func (s *Scalar) Bit(i int) int { return int(s.l[i/64]>>(i%64)) & 1 }

// SignedRadix16 returns 64 digits d_i in [-8, 8) with s = sum d_i * 16^i.
// The fixed-base table then needs only the multiples 1..8 of each 16^i B,
// and a digit's sign becomes a conditional negation. s must be below 2^255.
func (s *Scalar) SignedRadix16() [64]int8 {
	b := s.Bytes()
	var d [64]int8
	for i := 0; i < 32; i++ {
		d[2*i] = int8(b[i] & 15)
		d[2*i+1] = int8(b[i] >> 4)
	}
	for i := 0; i < 63; i++ {
		carry := (d[i] + 8) >> 4
		d[i] -= carry << 4
		d[i+1] += carry
	}
	return d
}

// NAF returns the width-w non-adjacent form of s: 256 digits, each zero or
// odd with |d| < 2^(w-1), and no two nonzero digits within w of each other.
// It branches on the digits, so it is only for public scalars (verification).
func (s *Scalar) NAF(w uint) [256]int8 {
	var naf [256]int8
	// A 5-limb copy so the carries never fall off the top.
	var x [5]uint64
	copy(x[:], s.l[:])
	width := uint64(1) << w
	mask := width - 1
	pos := 0
	for pos < 256 {
		if (x[pos/64]>>(pos%64))&1 == 0 {
			pos++
			continue
		}
		// Read w bits starting at pos.
		idx := pos / 64
		sh := uint(pos % 64)
		win := x[idx] >> sh
		if sh+w > 64 && idx < 4 {
			win |= x[idx+1] << (64 - sh)
		}
		win &= mask
		var d int64
		if win >= width/2 {
			d = int64(win) - int64(width)
		} else {
			d = int64(win)
		}
		naf[pos] = int8(d)
		// Subtract d * 2^pos from x so the window becomes zero.
		addAt(&x, pos, -d)
		pos += int(w)
	}
	return naf
}

// addAt adds v * 2^pos to x (v may be negative), with carries or borrows.
func addAt(x *[5]uint64, pos int, v int64) {
	idx := pos / 64
	sh := uint(pos % 64)
	if v >= 0 {
		lo := uint64(v) << sh
		hi := uint64(0)
		if sh > 0 {
			hi = uint64(v) >> (64 - sh)
		}
		var c uint64
		x[idx], c = bits.Add64(x[idx], lo, 0)
		for i := idx + 1; i < 5; i++ {
			add := uint64(0)
			if i == idx+1 {
				add = hi
			}
			x[i], c = bits.Add64(x[i], add, c)
		}
		return
	}
	u := uint64(-v)
	lo := u << sh
	hi := uint64(0)
	if sh > 0 {
		hi = u >> (64 - sh)
	}
	var b uint64
	x[idx], b = bits.Sub64(x[idx], lo, 0)
	for i := idx + 1; i < 5; i++ {
		sub := uint64(0)
		if i == idx+1 {
			sub = hi
		}
		x[i], b = bits.Sub64(x[i], sub, b)
	}
}
