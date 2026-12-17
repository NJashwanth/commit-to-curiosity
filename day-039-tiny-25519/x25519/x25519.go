// Package x25519 implements the X25519 Diffie-Hellman function of RFC 7748
// with a constant-time Montgomery ladder over the field package.
package x25519

import (
	"crypto/subtle"
	"errors"

	"tiny25519/edwards"
	"tiny25519/field"
	"tiny25519/scalar"
)

// Basepoint is the u-coordinate 9 of the Curve25519 generator.
var Basepoint = [32]byte{9}

// Clamp applies RFC 7748's decodeScalar25519: clear the low three bits so
// the scalar is a multiple of the cofactor 8, clear bit 255 and set bit 254
// so every scalar has the same length.
func Clamp(k *[32]byte) {
	k[0] &= 248
	k[31] &= 127
	k[31] |= 64
}

// ScalarMult returns scalar * point on the Montgomery curve, clamping the
// scalar first. It does not reject low-order points; X25519 does.
func ScalarMult(scalar, point *[32]byte) [32]byte {
	k := *scalar
	Clamp(&k)
	return Ladder(&k, point, 255)
}

// Ladder runs the Montgomery ladder over the low `bits` bits of k with no
// clamping. Each step does the same field operations whatever the key bit
// is; the bit only decides a masked swap.
func Ladder(k, point *[32]byte, bits int) [32]byte {
	var x1, x2, z2, x3, z3 field.Element
	x1.SetBytes(point[:]) // the top bit of u is ignored
	x2 = field.One()
	x3.Set(&x1)
	z3 = field.One()

	swap := 0
	for t := bits - 1; t >= 0; t-- {
		kt := int(k[t>>3]>>(t&7)) & 1
		swap ^= kt
		x2.Swap(&x3, swap)
		z2.Swap(&z3, swap)
		swap = kt
		ladderStep(&x1, &x2, &z2, &x3, &z3)
	}
	x2.Swap(&x3, swap)
	z2.Swap(&z3, swap)

	z2.Invert(&z2)
	x2.Mul(&x2, &z2)
	return x2.Bytes()
}

// ladderStep is one differential addition and doubling, RFC 7748 section 5.
// (x2:z2) becomes 2*(x2:z2) and (x3:z3) becomes (x2:z2) + (x3:z3), using
// x1, the difference between them.
func ladderStep(x1, x2, z2, x3, z3 *field.Element) {
	var a, aa, b, bb, e, c, d, da, cb, t field.Element
	a.Add(x2, z2)
	aa.Square(&a)
	b.Sub(x2, z2)
	bb.Square(&b)
	e.Sub(&aa, &bb)
	c.Add(x3, z3)
	d.Sub(x3, z3)
	da.Mul(&d, &a)
	cb.Mul(&c, &b)

	t.Add(&da, &cb)
	x3.Square(&t)
	t.Sub(&da, &cb)
	t.Square(&t)
	z3.Mul(x1, &t)

	x2.Mul(&aa, &bb)
	t.Mul32(&e, 121665) // a24 = (486662 - 2) / 4
	t.Add(&aa, &t)
	z2.Mul(&e, &t)
}

// ErrLowOrder is returned when the shared secret is all zeros, which
// happens exactly when the peer's point has small order.
var ErrLowOrder = errors.New("x25519: low-order input point")

// X25519 is the RFC 7748 function: it computes scalar * point and rejects an
// all-zero result, as crypto/ecdh and the RFC's "check" both do.
func X25519(scalar, point []byte) ([]byte, error) {
	if len(scalar) != 32 || len(point) != 32 {
		return nil, errors.New("x25519: scalar and point must be 32 bytes")
	}
	var k, u [32]byte
	copy(k[:], scalar)
	copy(u[:], point)
	out := ScalarMult(&k, &u)
	var zero [32]byte
	if subtle.ConstantTimeCompare(out[:], zero[:]) == 1 {
		return nil, ErrLowOrder
	}
	return out[:], nil
}

// PublicKey returns the X25519 public key for a 32-byte private key.
func PublicKey(private *[32]byte) [32]byte {
	return baseMult(private)
}

// baseMult computes k*B on edwards25519 with the constant-time fixed-base
// table and maps the result to Montgomery form, u = (1 + y) / (1 - y).
// The generator B corresponds to u = 9, and B has prime order L, so the
// clamped scalar can be reduced mod L first. It is about 3x faster than
// running the ladder on u = 9 and gives the same answer.
func baseMult(k *[32]byte) [32]byte {
	c := *k
	Clamp(&c)
	var s scalar.Scalar
	s.SetBytesModOrder(c[:])
	var p edwards.Point
	p.ScalarBaseMult(&s)
	return p.MontgomeryU()
}

// PublicKeyLadder is PublicKey computed with the ladder on u = 9.
func PublicKeyLadder(private *[32]byte) [32]byte {
	return ScalarMult(private, &Basepoint)
}

// LeakyLadder is a deliberately broken ladder for the timing experiment: it
// starts at the highest set bit, so its running time depends on how many
// leading zeros the secret has. That is the bug behind the 2011 remote
// timing attack on OpenSSL's ECDSA (Brumley and Tuveri). Do not use it.
func LeakyLadder(k, point *[32]byte) [32]byte {
	top := 0
	for t := 255; t >= 0; t-- {
		if k[t>>3]>>(t&7)&1 == 1 {
			top = t + 1
			break
		}
	}
	return Ladder(k, point, top)
}
