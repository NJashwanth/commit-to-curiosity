package ctcheck

import (
	"math/rand/v2"

	"tiny25519/ed25519"
	"tiny25519/edwards"
	"tiny25519/scalar"
	"tiny25519/x25519"
)

type signIn struct {
	k ed25519.PrivateKey
	m []byte
}

func randBytes(r *rand.Rand, n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(r.Uint32())
	}
	return b
}

func randScalar(r *rand.Rand) scalar.Scalar {
	var s scalar.Scalar
	s.SetUniformBytes(randBytes(r, 64))
	return s
}

// Targets returns the timing experiments. Each constant-time routine is
// paired with a leaky one so the test shows it can see a leak.
func Targets() []Target {
	type ladderIn struct{ k, u [32]byte }
	u := x25519.Basepoint
	fixedK := [32]byte{}
	x25519.Clamp(&fixedK)
	var fixedS scalar.Scalar
	fixedS.SetBytesModOrder([]byte{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
	g := edwards.Generator()
	var zero scalar.Scalar
	fixedSeed := make([]byte, 32)
	fixedPriv := ed25519.NewKeyFromSeed(fixedSeed)

	return []Target{
		{
			Name: "X25519 ladder: fixed key vs random keys",
			Prepare: func(c int, r *rand.Rand) any {
				in := ladderIn{u: u}
				if c == 0 {
					in.k = fixedK
				} else {
					copy(in.k[:], randBytes(r, 32))
				}
				return &in
			},
			Run: func(x any) { in := x.(*ladderIn); x25519.ScalarMult(&in.k, &in.u) },
		},
		{
			Name: "leaky ladder: 16 leading zero bits vs full length",
			Prepare: func(c int, r *rand.Rand) any {
				in := ladderIn{u: u}
				copy(in.k[:], randBytes(r, 32))
				if c == 0 {
					in.k[31], in.k[30] = 0, 0 // bits 240..255 clear
				} else {
					in.k[31] |= 0x40
					in.k[31] &= 0x7f
				}
				return &in
			},
			Run: func(x any) { in := x.(*ladderIn); x25519.LeakyLadder(&in.k, &in.u) },
		},
		{
			Name: "fixed-base table: scalar 1 vs random scalars",
			Prepare: func(c int, r *rand.Rand) any {
				if c == 0 {
					s := fixedS
					return &s
				}
				s := randScalar(r)
				return &s
			},
			Run: func(x any) { var p edwards.Point; p.ScalarBaseMult(x.(*scalar.Scalar)) },
		},
		{
			Name: "variable-time NAF used on a secret: scalar 1 vs random",
			Prepare: func(c int, r *rand.Rand) any {
				if c == 0 {
					s := fixedS
					return &s
				}
				s := randScalar(r)
				return &s
			},
			Run: func(x any) {
				var p edwards.Point
				p.VarTimeDoubleScalarBaseMult(&zero, &g, x.(*scalar.Scalar))
			},
		},
		{
			// Messages are random in both classes, so the nonce changes on
			// every call and only the key is fixed.
			Name: "Ed25519 sign: fixed key vs random keys",
			Prepare: func(c int, r *rand.Rand) any {
				k := fixedPriv
				if c == 1 {
					k = ed25519.NewKeyFromSeed(randBytes(r, 32))
				}
				return &signIn{k, randBytes(r, 32)}
			},
			Run: func(x any) { in := x.(*signIn); ed25519.Sign(in.k, in.m) },
		},
	}
}
