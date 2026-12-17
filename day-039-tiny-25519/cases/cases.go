// Package cases builds the edge-case signatures that separate one Ed25519
// verifier from another. Every case is derived from fixed seeds, so the
// same bytes come out on every run and can be fed to other libraries.
package cases

import (
	"fmt"

	"tiny25519/ed25519"
	"tiny25519/edwards"
	"tiny25519/scalar"
	"tiny25519/sha512"
)

// Case is one (public key, message, signature) triple with the verdict each
// of tiny-25519's rule sets should reach.
type Case struct {
	Name   string          `json:"name"`
	Note   string          `json:"note"`
	Pub    []byte          `json:"pub"`
	Msg    []byte          `json:"msg"`
	Sig    []byte          `json:"sig"`
	Expect map[string]bool `json:"expect"` // rule set name -> valid
}

// Rules lists the rule sets in report order.
var Rules = []ed25519.Options{ed25519.Go, ed25519.RFC8032, ed25519.ZIP215, ed25519.Strict}

func expect(goV, rfc, zip, strict bool) map[string]bool {
	return map[string]bool{"go": goV, "rfc8032": rfc, "zip215": zip, "strict": strict}
}

// hashScalar returns SHA-512(parts...) mod L.
func hashScalar(parts ...[]byte) scalar.Scalar {
	h := sha512.Sum512(parts...)
	var s scalar.Scalar
	s.SetUniformBytes(h[:])
	return s
}

// seeded returns a scalar from a label, for deterministic secrets.
func seeded(label string) scalar.Scalar { return hashScalar([]byte("tiny-25519 cases: " + label)) }

func enc(p *edwards.Point) []byte { b := p.Bytes(); return b[:] }

func sig(R []byte, S *scalar.Scalar) []byte {
	sb := S.Bytes()
	return append(append([]byte{}, R...), sb[:]...)
}

// kMod8 returns k mod 8 for k = H(R || A || M) mod L.
func kMod8(R, A, M []byte) int {
	k := hashScalar(R, A, M)
	b := k.Bytes()
	return int(b[0] & 7)
}

// findMsg returns the first message "<prefix> #i" for which want(k mod 8)
// holds.
func findMsg(prefix string, R, A []byte, want func(int) bool) []byte {
	for i := 0; ; i++ {
		m := []byte(fmt.Sprintf("%s #%d", prefix, i))
		if want(kMod8(R, A, m)) {
			return m
		}
	}
}

// signWith signs M for secret a under the public encoding Aenc, with R =
// rB + extra (extra may be the identity).
func signWith(a, r *scalar.Scalar, extra *edwards.Point, Aenc, M []byte) []byte {
	var R edwards.Point
	R.ScalarBaseMult(r)
	R.Add(&R, extra)
	Renc := enc(&R)
	k := hashScalar(Renc, Aenc, M)
	var S scalar.Scalar
	S.MulAdd(&k, a, r)
	return sig(Renc, &S)
}

// All returns the edge cases in report order.
func All() []Case {
	T := edwards.TorsionPoints() // T[i] = i*T1, T1 of order 8
	id := edwards.Identity()
	var out []Case

	// 1. An ordinary signature.
	priv := ed25519.NewKeyFromSeed(make([]byte, 32))
	m := []byte("hello")
	good := ed25519.Sign(priv, m)
	out = append(out, Case{"honest", "an ordinary signature from crypto-correct keys",
		priv.Public(), m, good, expect(true, true, true, true)})

	// 2. Tampered message.
	out = append(out, Case{"wrong message", "the honest signature on a different message",
		priv.Public(), []byte("hellp"), good, expect(false, false, false, false)})

	// 3. S + L: the same point equation, but S is not reduced. Accepting it
	// makes every signature malleable.
	var Splus [32]byte
	copy(Splus[:], good[32:])
	L := scalar.Order()
	carry := 0
	for i := 0; i < 32; i++ {
		v := int(Splus[i]) + int(L[i]) + carry
		Splus[i] = byte(v)
		carry = v >> 8
	}
	out = append(out, Case{"S + L", "the honest signature with L added to S (malleability)",
		priv.Public(), m, append(append([]byte{}, good[:32]...), Splus[:]...), expect(false, false, false, false)})

	// 4 and 5. A and R both of small order and S = 0. Then SB - kA - R is
	// -(k + 3)T1 for R = T[3]... and the cofactorless equation holds only
	// when k = 5 (mod 8). The cofactored one holds for every message.
	A := enc(&T[1])
	R := enc(&T[3])
	var zero scalar.Scalar
	m4 := findMsg("small A and R", R, A, func(k int) bool { return k == 5 })
	out = append(out, Case{"small A and R, S = 0, k = 5 mod 8",
		"A has order 8, R = 3A, S = 0: SB = R + kA holds exactly",
		A, m4, sig(R, &zero), expect(true, true, true, false)})
	m5 := findMsg("small A and R", R, A, func(k int) bool { return k != 5 })
	out = append(out, Case{"small A and R, S = 0, other k",
		"same A and R on a message where only 8SB = 8R + 8kA holds",
		A, m5, sig(R, &zero), expect(false, true, true, false)})

	// 6 and 7. A mixed-order key A = aB + T1 and an honest signer: SB - kA
	// - R = -kT1, which is zero only when k = 0 (mod 8).
	a := seeded("mixed A")
	var Am edwards.Point
	Am.ScalarBaseMult(&a)
	Am.Add(&Am, &T[1])
	AmEnc := enc(&Am)
	r := seeded("mixed A nonce")
	var Rr edwards.Point
	Rr.ScalarBaseMult(&r)
	RrEnc := enc(&Rr)
	m6 := findMsg("mixed-order key", RrEnc, AmEnc, func(k int) bool { return k == 0 })
	out = append(out, Case{"mixed-order A, k = 0 mod 8",
		"A = aB + T (T of order 8), honest signer, the torsion part cancels",
		AmEnc, m6, signWith(&a, &r, &id, AmEnc, m6), expect(true, true, true, true)})
	m7 := findMsg("mixed-order key", RrEnc, AmEnc, func(k int) bool { return k != 0 })
	out = append(out, Case{"mixed-order A, k != 0 mod 8",
		"same key on a message where the torsion part survives",
		AmEnc, m7, signWith(&a, &r, &id, AmEnc, m7), expect(false, true, true, false)})

	// 8. A mixed-order R from an otherwise honest signer.
	m8 := []byte("mixed-order R")
	pubH := priv.Public()
	ah := seeded("honest a for R")
	var Ah edwards.Point
	Ah.ScalarBaseMult(&ah)
	AhEnc := enc(&Ah)
	_ = pubH
	out = append(out, Case{"mixed-order R",
		"R = rB + T: only the cofactored equation ignores T",
		AhEnc, m8, signWith(&ah, &r, &T[1], AhEnc, m8), expect(false, true, true, false)})

	// 9. The identity as public key (a = 0): one (R, S) = (rB, r) verifies
	// every message.
	idEnc := enc(&id)
	rs := seeded("identity key")
	var Rid edwards.Point
	Rid.ScalarBaseMult(&rs)
	sigAny := sig(enc(&Rid), &rs)
	out = append(out, Case{"identity public key",
		"A = (0, 1): one signature verifies every message",
		idEnc, []byte("any message at all"), sigAny, expect(true, true, true, false)})

	// 10. The same with the identity encoded non-canonically, y = p + 1.
	nc := edwards.NonCanonicalIdentity()
	out = append(out, Case{"non-canonical A (y = p + 1)",
		"the identity key again, encoded with y >= p",
		nc[:], []byte("any message at all"), sigAny, expect(true, false, true, false)})

	// 11. The identity with the sign bit set ("negative zero").
	nz := make([]byte, 32)
	nz[0], nz[31] = 1, 0x80
	out = append(out, Case{"negative-zero A",
		"the identity key with the sign bit of x = 0 set",
		nz, []byte("any message at all"), sigAny, expect(true, false, true, false)})

	// 12. A non-canonical R: R = identity encoded as y = p + 1 and S = ka,
	// so SB - kA is the identity.
	m12 := []byte("non-canonical R")
	k12 := hashScalar(nc[:], AhEnc, m12)
	var S12 scalar.Scalar
	S12.Mul(&k12, &ah)
	out = append(out, Case{"non-canonical R (y = p + 1)",
		"R is the identity encoded with y >= p, S = ka",
		AhEnc, m12, sig(nc[:], &S12), expect(false, false, true, false)})

	// 13 and 14. Encodings that are not points.
	off := offCurve()
	out = append(out, Case{"A not on the curve", "y has no matching x",
		off, m, good, expect(false, false, false, false)})
	out = append(out, Case{"R not on the curve", "the honest S with an R that is not a point",
		priv.Public(), m, append(append([]byte{}, off...), good[32:]...), expect(false, false, false, false)})
	return out
}

// offCurve returns the encoding of the smallest y that is not on the curve.
func offCurve() []byte {
	for y := byte(2); ; y++ {
		b := make([]byte, 32)
		b[0] = y
		var p edwards.Point
		if _, err := p.SetBytes(b, edwards.Lenient); err != nil {
			return b
		}
	}
}
