// Package ed25519 implements Ed25519 signatures (RFC 8032) on top of the
// edwards, scalar and sha512 packages, with a choice of verification rules.
//
// Implementations that all follow RFC 8032 still disagree on which
// signatures are valid, because the RFC leaves three choices open: whether
// to check the cofactored equation 8SB = 8R + 8kA or the cofactorless
// SB = R + kA, whether to accept non-canonical encodings of A and R, and
// whether to reject small-order keys. Options makes each choice explicit.
package ed25519

import (
	"crypto/subtle"
	"errors"

	"tiny25519/edwards"
	"tiny25519/scalar"
	"tiny25519/sha512"
)

// Sizes in bytes.
const (
	PublicKeySize  = 32
	PrivateKeySize = 64 // seed || public key, like crypto/ed25519
	SignatureSize  = 64
	SeedSize       = 32
)

// PrivateKey is the 32-byte seed followed by the 32-byte public key.
type PrivateKey []byte

// PublicKey is the 32-byte encoding of A.
type PublicKey []byte

// NewKeyFromSeed derives a key pair from a 32-byte seed: h = SHA-512(seed),
// the secret scalar a is the clamped first half of h, and A = aB.
func NewKeyFromSeed(seed []byte) PrivateKey {
	if len(seed) != SeedSize {
		panic("ed25519: seed must be 32 bytes")
	}
	a, _ := expand(seed)
	var A edwards.Point
	A.ScalarBaseMult(&a)
	enc := A.Bytes()
	priv := make([]byte, PrivateKeySize)
	copy(priv, seed)
	copy(priv[32:], enc[:])
	return priv
}

// expand returns the secret scalar and the 32-byte nonce prefix.
func expand(seed []byte) (scalar.Scalar, []byte) {
	h := sha512.Sum512(seed)
	h[0] &= 248
	h[31] &= 127
	h[31] |= 64
	var a scalar.Scalar
	a.SetBytesModOrder(h[:32]) // aB is the same for a and a mod L
	return a, h[32:]
}

// Public returns the public key half of priv.
func (priv PrivateKey) Public() PublicKey {
	p := make([]byte, PublicKeySize)
	copy(p, priv[32:])
	return p
}

// Seed returns the seed half of priv.
func (priv PrivateKey) Seed() []byte {
	s := make([]byte, SeedSize)
	copy(s, priv[:32])
	return s
}

// Sign returns the RFC 8032 signature (R, S) of msg:
// r = H(prefix || M), R = rB, k = H(R || A || M), S = r + k*a (mod L).
// The nonce is a hash of the secret prefix and the message, so the same
// message always gets the same signature and no random number is needed.
func Sign(priv PrivateKey, msg []byte) []byte {
	if len(priv) != PrivateKeySize {
		panic("ed25519: bad private key length")
	}
	a, prefix := expand(priv[:32])
	pub := priv[32:]

	rh := sha512.Sum512(prefix, msg)
	var r scalar.Scalar
	r.SetUniformBytes(rh[:])
	var R edwards.Point
	R.ScalarBaseMult(&r)
	Renc := R.Bytes()

	kh := sha512.Sum512(Renc[:], pub, msg)
	var k scalar.Scalar
	k.SetUniformBytes(kh[:])

	var S scalar.Scalar
	S.MulAdd(&k, &a, &r)
	Senc := S.Bytes()

	sig := make([]byte, SignatureSize)
	copy(sig, Renc[:])
	copy(sig[32:], Senc[:])
	return sig
}

// Options picks the verification rules.
type Options struct {
	// Name labels the rule set in reports.
	Name string
	// Cofactored checks 8(SB - kA - R) = 0 instead of SB - kA = R.
	Cofactored bool
	// StrictA and StrictR reject non-canonical encodings (y >= p, or x = 0
	// with the sign bit set) of the public key and of R.
	StrictA, StrictR bool
	// RejectSmallOrder rejects A or R of order 1, 2, 4 or 8.
	RejectSmallOrder bool
	// CompareREncoding compares the 32 bytes of R with the encoding of
	// SB - kA, as crypto/ed25519 does, rather than comparing points. With
	// it, a non-canonical R can never verify. It implies the cofactorless
	// equation, so Cofactored is ignored when it is set.
	CompareREncoding bool
}

// The rule sets the report compares. S >= L is rejected by all of them.
var (
	// Go matches crypto/ed25519: lenient A, R compared as bytes,
	// cofactorless.
	Go = Options{Name: "go", CompareREncoding: true}
	// RFC8032 follows the RFC's MUSTs: canonical A and R, cofactored.
	RFC8032 = Options{Name: "rfc8032", Cofactored: true, StrictA: true, StrictR: true}
	// ZIP215 is Zcash's rule set: any encoding accepted, cofactored. It
	// was designed so batch and single verification always agree.
	ZIP215 = Options{Name: "zip215", Cofactored: true}
	// Strict is in the style of libsodium and ed25519-dalek's
	// verify_strict: canonical encodings, no small-order A or R,
	// cofactorless.
	Strict = Options{Name: "strict", StrictA: true, StrictR: true, RejectSmallOrder: true, CompareREncoding: true}
)

// Verification errors.
var (
	ErrBadLength     = errors.New("ed25519: bad public key or signature length")
	ErrBadPublicKey  = errors.New("ed25519: invalid public key encoding")
	ErrBadR          = errors.New("ed25519: invalid R encoding")
	ErrBadS          = errors.New("ed25519: S is not below L")
	ErrSmallOrder    = errors.New("ed25519: small-order public key or R")
	ErrBadSignature  = errors.New("ed25519: signature does not verify")
	ErrBatchMismatch = errors.New("ed25519: batch inputs differ in length")
)

// Verify reports whether sig is a valid signature of msg by pub under
// crypto/ed25519's rules.
func Verify(pub PublicKey, msg, sig []byte) bool {
	return VerifyWithOptions(pub, msg, sig, Go) == nil
}

func mode(strict bool) edwards.DecodeMode {
	if strict {
		return edwards.Strict
	}
	return edwards.Lenient
}

// parsed holds the decoded pieces of one signature check.
type parsed struct {
	A, R edwards.Point
	S, k scalar.Scalar
}

func parse(pub PublicKey, msg, sig []byte, o Options) (*parsed, error) {
	if len(pub) != PublicKeySize || len(sig) != SignatureSize {
		return nil, ErrBadLength
	}
	var p parsed
	if _, err := p.A.SetBytes(pub, mode(o.StrictA)); err != nil {
		return nil, ErrBadPublicKey
	}
	if !o.CompareREncoding || o.RejectSmallOrder {
		if _, err := p.R.SetBytes(sig[:32], mode(o.StrictR)); err != nil {
			return nil, ErrBadR
		}
	}
	if _, err := p.S.SetCanonicalBytes(sig[32:]); err != nil {
		return nil, ErrBadS
	}
	if o.RejectSmallOrder && (p.A.IsSmallOrder() == 1 || p.R.IsSmallOrder() == 1) {
		return nil, ErrSmallOrder
	}
	kh := sha512.Sum512(sig[:32], pub, msg)
	p.k.SetUniformBytes(kh[:])
	return &p, nil
}

// VerifyWithOptions checks sig under the rules in o and says why it fails.
func VerifyWithOptions(pub PublicKey, msg, sig []byte, o Options) error {
	p, err := parse(pub, msg, sig, o)
	if err != nil {
		return err
	}
	// Rcheck = SB - kA, computed as k(-A) + SB. Computing (L - k)A instead
	// looks the same but is not: when A has a small-order component, L*A
	// is not the identity, and the result differs from every other
	// implementation (see cases).
	var negA, check edwards.Point
	negA.Negate(&p.A)
	check.VarTimeDoubleScalarBaseMult(&p.k, &negA, &p.S)

	if o.CompareREncoding {
		enc := check.Bytes()
		if subtle.ConstantTimeCompare(enc[:], sig[:32]) != 1 {
			return ErrBadSignature
		}
		return nil
	}
	if o.Cofactored {
		var diff edwards.Point
		diff.Sub(&check, &p.R)
		diff.MultByCofactor(&diff)
		if diff.IsIdentity() != 1 {
			return ErrBadSignature
		}
		return nil
	}
	if check.Equal(&p.R) != 1 {
		return ErrBadSignature
	}
	return nil
}
