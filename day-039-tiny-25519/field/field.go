// Package field implements arithmetic in GF(2^255 - 19), the field under
// both Curve25519 and edwards25519.
//
// An element is five 51-bit limbs, v = l0 + l1*2^51 + l2*2^102 + l3*2^153 +
// l4*2^204. Limbs may run a few bits over 51 between operations; Bytes and
// Equal always reduce fully first. Every operation is constant time: there
// are no branches or memory accesses that depend on the values.
package field

import (
	"crypto/subtle"
	"encoding/binary"
	"errors"
	"math/bits"
)

// Element is a field element. The zero value is 0.
type Element struct {
	l0, l1, l2, l3, l4 uint64
}

const mask51 = 1<<51 - 1

var (
	feZero   = Element{}
	feOne    = Element{1, 0, 0, 0, 0}
	feSqrtM1 = Element{0x61b274a0ea0b0, 0xd5a5fc8f189d, 0x7ef5e9cbd0c60, 0x78595a6804c9e, 0x2b8324804fc1d}
)

// Zero returns 0.
func Zero() Element { return feZero }

// One returns 1.
func One() Element { return feOne }

// SqrtM1 returns 2^((p-1)/4), a square root of -1.
func SqrtM1() Element { return feSqrtM1 }

// FromLimbs builds an element from five 51-bit limbs (used for constants).
func FromLimbs(l0, l1, l2, l3, l4 uint64) Element { return Element{l0, l1, l2, l3, l4} }

// FromUint64 returns x as a field element.
func FromUint64(x uint64) Element {
	return Element{x & mask51, x >> 51, 0, 0, 0}
}

// carry brings every limb back under 2^51 plus a small excess. The carry out
// of the top limb wraps around times 19 because 2^255 = 19 (mod p).
func (v *Element) carry() *Element {
	c0 := v.l0 >> 51
	c1 := v.l1 >> 51
	c2 := v.l2 >> 51
	c3 := v.l3 >> 51
	c4 := v.l4 >> 51
	v.l0 = v.l0&mask51 + c4*19
	v.l1 = v.l1&mask51 + c0
	v.l2 = v.l2&mask51 + c1
	v.l3 = v.l3&mask51 + c2
	v.l4 = v.l4&mask51 + c3
	return v
}

// reduce brings v to its unique representative in [0, p).
func (v *Element) reduce() *Element {
	v.carry()
	// c is 1 exactly when v >= p, that is when v + 19 >= 2^255.
	c := (v.l0 + 19) >> 51
	c = (v.l1 + c) >> 51
	c = (v.l2 + c) >> 51
	c = (v.l3 + c) >> 51
	c = (v.l4 + c) >> 51
	// v - p = v + 19 - 2^255: add 19*c, carry, and drop bit 255.
	v.l0 += 19 * c
	v.l1 += v.l0 >> 51
	v.l0 &= mask51
	v.l2 += v.l1 >> 51
	v.l1 &= mask51
	v.l3 += v.l2 >> 51
	v.l2 &= mask51
	v.l4 += v.l3 >> 51
	v.l3 &= mask51
	v.l4 &= mask51
	return v
}

// Add sets v = a + b and returns v.
func (v *Element) Add(a, b *Element) *Element {
	v.l0 = a.l0 + b.l0
	v.l1 = a.l1 + b.l1
	v.l2 = a.l2 + b.l2
	v.l3 = a.l3 + b.l3
	v.l4 = a.l4 + b.l4
	return v.carry()
}

// Sub sets v = a - b and returns v. It adds 2p first so no limb goes
// negative.
func (v *Element) Sub(a, b *Element) *Element {
	v.l0 = (a.l0 + 0xFFFFFFFFFFFDA) - b.l0
	v.l1 = (a.l1 + 0xFFFFFFFFFFFFE) - b.l1
	v.l2 = (a.l2 + 0xFFFFFFFFFFFFE) - b.l2
	v.l3 = (a.l3 + 0xFFFFFFFFFFFFE) - b.l3
	v.l4 = (a.l4 + 0xFFFFFFFFFFFFE) - b.l4
	return v.carry()
}

// Negate sets v = -a and returns v.
func (v *Element) Negate(a *Element) *Element {
	return v.Sub(&feZero, a)
}

// u128 is a 128-bit accumulator.
type u128 struct{ lo, hi uint64 }

func mul64(a, b uint64) u128 {
	hi, lo := bits.Mul64(a, b)
	return u128{lo, hi}
}

func addMul64(v u128, a, b uint64) u128 {
	hi, lo := bits.Mul64(a, b)
	lo, c := bits.Add64(lo, v.lo, 0)
	hi, _ = bits.Add64(hi, v.hi, c)
	return u128{lo, hi}
}

// shr51 returns v >> 51; the result fits in 64 bits for our inputs.
func shr51(v u128) uint64 { return v.hi<<13 | v.lo>>51 }

// Mul sets v = a * b and returns v.
//
// Schoolbook multiplication of 5x5 limbs. A product limb at position 5 or
// above stands for 2^255 * x = 19 * x, so it folds back down times 19.
func (v *Element) Mul(a, b *Element) *Element {
	a0, a1, a2, a3, a4 := a.l0, a.l1, a.l2, a.l3, a.l4
	b0, b1, b2, b3, b4 := b.l0, b.l1, b.l2, b.l3, b.l4
	b1_19, b2_19, b3_19, b4_19 := b1*19, b2*19, b3*19, b4*19

	r0 := mul64(a0, b0)
	r0 = addMul64(r0, a1, b4_19)
	r0 = addMul64(r0, a2, b3_19)
	r0 = addMul64(r0, a3, b2_19)
	r0 = addMul64(r0, a4, b1_19)

	r1 := mul64(a0, b1)
	r1 = addMul64(r1, a1, b0)
	r1 = addMul64(r1, a2, b4_19)
	r1 = addMul64(r1, a3, b3_19)
	r1 = addMul64(r1, a4, b2_19)

	r2 := mul64(a0, b2)
	r2 = addMul64(r2, a1, b1)
	r2 = addMul64(r2, a2, b0)
	r2 = addMul64(r2, a3, b4_19)
	r2 = addMul64(r2, a4, b3_19)

	r3 := mul64(a0, b3)
	r3 = addMul64(r3, a1, b2)
	r3 = addMul64(r3, a2, b1)
	r3 = addMul64(r3, a3, b0)
	r3 = addMul64(r3, a4, b4_19)

	r4 := mul64(a0, b4)
	r4 = addMul64(r4, a1, b3)
	r4 = addMul64(r4, a2, b2)
	r4 = addMul64(r4, a3, b1)
	r4 = addMul64(r4, a4, b0)

	return v.finish(r0, r1, r2, r3, r4)
}

func (v *Element) finish(r0, r1, r2, r3, r4 u128) *Element {
	c0 := shr51(r0)
	c1 := shr51(r1)
	c2 := shr51(r2)
	c3 := shr51(r3)
	c4 := shr51(r4)
	v.l0 = r0.lo&mask51 + c4*19
	v.l1 = r1.lo&mask51 + c0
	v.l2 = r2.lo&mask51 + c1
	v.l3 = r3.lo&mask51 + c2
	v.l4 = r4.lo&mask51 + c3
	return v.carry()
}

// Square sets v = a * a and returns v. It saves about a third of the
// multiplications by doubling the cross terms.
func (v *Element) Square(a *Element) *Element {
	l0, l1, l2, l3, l4 := a.l0, a.l1, a.l2, a.l3, a.l4
	l0_2 := l0 * 2
	l1_2 := l1 * 2
	l1_38 := l1 * 38
	l2_38 := l2 * 38
	l3_38 := l3 * 38
	l3_19 := l3 * 19
	l4_19 := l4 * 19

	r0 := mul64(l0, l0)
	r0 = addMul64(r0, l1_38, l4)
	r0 = addMul64(r0, l2_38, l3)

	r1 := mul64(l0_2, l1)
	r1 = addMul64(r1, l2_38, l4)
	r1 = addMul64(r1, l3_19, l3)

	r2 := mul64(l0_2, l2)
	r2 = addMul64(r2, l1, l1)
	r2 = addMul64(r2, l3_38, l4)

	r3 := mul64(l0_2, l3)
	r3 = addMul64(r3, l1_2, l2)
	r3 = addMul64(r3, l4_19, l4)

	r4 := mul64(l0_2, l4)
	r4 = addMul64(r4, l1_2, l3)
	r4 = addMul64(r4, l2, l2)

	return v.finish(r0, r1, r2, r3, r4)
}

// Mul32 sets v = a * x for a small constant x and returns v.
func (v *Element) Mul32(a *Element, x uint32) *Element {
	r0 := mul64(a.l0, uint64(x))
	r1 := mul64(a.l1, uint64(x))
	r2 := mul64(a.l2, uint64(x))
	r3 := mul64(a.l3, uint64(x))
	r4 := mul64(a.l4, uint64(x))
	return v.finish(r0, r1, r2, r3, r4)
}

// squareN sets v = a^(2^n).
func (v *Element) squareN(a *Element, n int) *Element {
	v.Square(a)
	for i := 1; i < n; i++ {
		v.Square(v)
	}
	return v
}

// pow2250 returns z^(2^250 - 1) and z^11, the shared start of the inversion
// and square root addition chains.
func pow2250(z *Element) (t0, z11 Element) {
	var z2, z9, z2_5_0, z2_10_0, z2_20_0, z2_50_0, z2_100_0, t Element
	z2.Square(z)              // 2
	t.squareN(&z2, 2)         // 8
	z9.Mul(&t, z)             // 9
	z11.Mul(&z9, &z2)         // 11
	t.Square(&z11)            // 22
	z2_5_0.Mul(&t, &z9)       // 2^5 - 1
	t.squareN(&z2_5_0, 5)     // 2^10 - 2^5
	z2_10_0.Mul(&t, &z2_5_0)  // 2^10 - 1
	t.squareN(&z2_10_0, 10)   // 2^20 - 2^10
	z2_20_0.Mul(&t, &z2_10_0) // 2^20 - 1
	t.squareN(&z2_20_0, 20)   // 2^40 - 2^20
	t.Mul(&t, &z2_20_0)       // 2^40 - 1
	t.squareN(&t, 10)         // 2^50 - 2^10
	z2_50_0.Mul(&t, &z2_10_0) // 2^50 - 1
	t.squareN(&z2_50_0, 50)   // 2^100 - 2^50
	z2_100_0.Mul(&t, &z2_50_0)
	t.squareN(&z2_100_0, 100) // 2^200 - 2^100
	t.Mul(&t, &z2_100_0)      // 2^200 - 1
	t.squareN(&t, 50)         // 2^250 - 2^50
	t0.Mul(&t, &z2_50_0)      // 2^250 - 1
	return t0, z11
}

// Invert sets v = 1/z (mod p) and returns v, computing z^(p-2) by Fermat.
// Invert(0) is 0.
func (v *Element) Invert(z *Element) *Element {
	t, z11 := pow2250(z)
	t.squareN(&t, 5) // 2^255 - 2^5
	return v.Mul(&t, &z11)
}

// Pow22523 sets v = z^((p-5)/8) = z^(2^252 - 3), the core of the square
// root in point decoding.
func (v *Element) Pow22523(z *Element) *Element {
	t, _ := pow2250(z)
	t.squareN(&t, 2) // 2^252 - 4
	return v.Mul(&t, z)
}

// Set sets v = a and returns v.
func (v *Element) Set(a *Element) *Element {
	*v = *a
	return v
}

// SetBytes sets v from 32 little-endian bytes. The top bit is ignored, as
// RFC 7748 asks, and values between p and 2^255 are accepted and reduced.
// Callers that must reject non-canonical encodings check with IsCanonical.
func (v *Element) SetBytes(b []byte) (*Element, error) {
	if len(b) != 32 {
		return nil, errors.New("field: element must be 32 bytes")
	}
	v.l0 = binary.LittleEndian.Uint64(b[0:8]) & mask51
	v.l1 = (binary.LittleEndian.Uint64(b[6:14]) >> 3) & mask51
	v.l2 = (binary.LittleEndian.Uint64(b[12:20]) >> 6) & mask51
	v.l3 = (binary.LittleEndian.Uint64(b[19:27]) >> 1) & mask51
	v.l4 = (binary.LittleEndian.Uint64(b[24:32]) >> 12) & mask51
	return v, nil
}

// IsCanonical reports whether the low 255 bits of b encode a value below p.
func IsCanonical(b []byte) bool {
	var v Element
	if _, err := v.SetBytes(b); err != nil {
		return false
	}
	out := v.Bytes()
	for i := 0; i < 31; i++ {
		if out[i] != b[i] {
			return false
		}
	}
	return out[31] == b[31]&0x7f
}

// Bytes returns the canonical 32-byte little-endian encoding of v.
func (v *Element) Bytes() [32]byte {
	t := *v
	t.reduce()
	var out [32]byte
	var buf [8]byte
	for i, l := range [5]uint64{t.l0, t.l1, t.l2, t.l3, t.l4} {
		bitsOff := i * 51
		binary.LittleEndian.PutUint64(buf[:], l<<uint(bitsOff%8))
		for j := 0; j < 8; j++ {
			off := bitsOff/8 + j
			if off >= 32 {
				break
			}
			out[off] |= buf[j]
		}
	}
	return out
}

// Equal returns 1 if v == u and 0 otherwise, in constant time.
func (v *Element) Equal(u *Element) int {
	a, b := v.Bytes(), u.Bytes()
	return subtle.ConstantTimeCompare(a[:], b[:])
}

// IsNegative returns 1 if v is odd once reduced. RFC 8032 calls the odd
// values negative and stores that bit as the sign of x.
func (v *Element) IsNegative() int {
	b := v.Bytes()
	return int(b[0] & 1)
}

// IsZero returns 1 if v == 0.
func (v *Element) IsZero() int {
	return v.Equal(&feZero)
}

// Select sets v = a if cond == 1 and v = b if cond == 0, in constant time.
func (v *Element) Select(a, b *Element, cond int) *Element {
	m := -uint64(cond & 1)
	v.l0 = (m & a.l0) | (^m & b.l0)
	v.l1 = (m & a.l1) | (^m & b.l1)
	v.l2 = (m & a.l2) | (^m & b.l2)
	v.l3 = (m & a.l3) | (^m & b.l3)
	v.l4 = (m & a.l4) | (^m & b.l4)
	return v
}

// Swap swaps v and u if cond == 1, in constant time.
func (v *Element) Swap(u *Element, cond int) {
	m := -uint64(cond & 1)
	t := m & (v.l0 ^ u.l0)
	v.l0 ^= t
	u.l0 ^= t
	t = m & (v.l1 ^ u.l1)
	v.l1 ^= t
	u.l1 ^= t
	t = m & (v.l2 ^ u.l2)
	v.l2 ^= t
	u.l2 ^= t
	t = m & (v.l3 ^ u.l3)
	v.l3 ^= t
	u.l3 ^= t
	t = m & (v.l4 ^ u.l4)
	v.l4 ^= t
	u.l4 ^= t
}

// Abs sets v = |a|: a if a is even, -a if it is odd.
func (v *Element) Abs(a *Element) *Element {
	var n Element
	n.Negate(a)
	return v.Select(&n, a, a.IsNegative())
}

// SqrtRatio sets v to a square root of u/v when one exists and returns
// (v, 1). If u/v is not a square it returns (v, 0) and v is undefined. The
// root returned is the non-negative (even) one. This is RFC 8032's
// decoding step: x = u v^3 (u v^7)^((p-5)/8), then fix it up by sqrt(-1).
func (r *Element) SqrtRatio(u, v *Element) (*Element, int) {
	var v2, v3, v7, uv3, uv7, x, check Element
	v2.Square(v)
	v3.Mul(&v2, v)
	v7.Square(&v3)
	v7.Mul(&v7, v)
	uv3.Mul(u, &v3)
	uv7.Mul(u, &v7)
	x.Pow22523(&uv7)
	x.Mul(&x, &uv3)

	check.Square(&x)
	check.Mul(&check, v) // v x^2
	var negU, negUi Element
	negU.Negate(u)
	negUi.Mul(&negU, &feSqrtM1)

	correct := check.Equal(u)
	flipped := check.Equal(&negU)
	flippedI := check.Equal(&negUi)

	var xi Element
	xi.Mul(&x, &feSqrtM1)
	x.Select(&xi, &x, flipped|flippedI)
	r.Abs(&x)
	return r, correct | flipped
}
