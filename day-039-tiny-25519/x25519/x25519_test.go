package x25519

import (
	"bytes"
	"crypto/ecdh"
	"encoding/hex"
	"math/rand/v2"
	"testing"
)

func h32(s string) *[32]byte {
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != 32 {
		panic("bad hex")
	}
	var a [32]byte
	copy(a[:], b)
	return &a
}

// RFC 7748 section 5.2.
func TestRFC7748Vectors(t *testing.T) {
	vectors := []struct{ k, u, out string }{
		{"a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4",
			"e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c",
			"c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"},
		{"4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d",
			"e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493",
			"95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"},
	}
	for _, v := range vectors {
		got := ScalarMult(h32(v.k), h32(v.u))
		if hex.EncodeToString(got[:]) != v.out {
			t.Fatalf("got %x want %s", got, v.out)
		}
	}
}

// RFC 7748 section 5.2 iterated test: k = X25519(k, u), u = old k.
func TestRFC7748Iterated(t *testing.T) {
	k, u := Basepoint, Basepoint
	n := 1000
	if !testing.Short() && *long {
		n = 1000000
	}
	want := map[int]string{
		1:       "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079",
		1000:    "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51",
		1000000: "7c3911e0ab2586fd864497297e575e6f3bc601c0883c30df5f4dd2d24f665424",
	}
	for i := 1; i <= n; i++ {
		out := ScalarMult(&k, &u)
		u, k = k, out
		if w, ok := want[i]; ok && hex.EncodeToString(k[:]) != w {
			t.Fatalf("iteration %d: got %x want %s", i, k, w)
		}
	}
}

// RFC 7748 section 6.1 Diffie-Hellman example.
func TestRFC7748DH(t *testing.T) {
	a := h32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
	b := h32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
	pa, pb := PublicKey(a), PublicKey(b)
	if hex.EncodeToString(pa[:]) != "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a" {
		t.Fatalf("alice public %x", pa)
	}
	if hex.EncodeToString(pb[:]) != "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f" {
		t.Fatalf("bob public %x", pb)
	}
	s1, err1 := X25519(a[:], pb[:])
	s2, err2 := X25519(b[:], pa[:])
	if err1 != nil || err2 != nil || !bytes.Equal(s1, s2) ||
		hex.EncodeToString(s1) != "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742" {
		t.Fatalf("shared secret %x %x", s1, s2)
	}
}

// Differential test against Go's crypto/ecdh on random keys, including
// non-canonical u-coordinates and u with the top bit set.
func TestAgainstCryptoECDH(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 12))
	curve := ecdh.X25519()
	for i := 0; i < 3000; i++ {
		var k, u [32]byte
		for j := range k {
			k[j] = byte(r.Uint32())
			u[j] = byte(r.Uint32())
		}
		if i%10 == 0 { // non-canonical u in [p, 2^255)
			for j := 1; j < 31; j++ {
				u[j] = 0xff
			}
			u[0] |= 0xed
			u[31] = 0x7f
		}
		priv, err := curve.NewPrivateKey(k[:])
		if err != nil {
			t.Fatal(err)
		}
		pubWant := priv.PublicKey().Bytes()
		pubGot := PublicKey(&k)
		pubLadder := PublicKeyLadder(&k)
		if !bytes.Equal(pubWant, pubGot[:]) || pubLadder != pubGot {
			t.Fatalf("public key mismatch for %x", k)
		}
		peer, err := curve.NewPublicKey(u[:])
		if err != nil {
			t.Fatal(err)
		}
		want, errW := priv.ECDH(peer)
		got, errG := X25519(k[:], u[:])
		if (errW == nil) != (errG == nil) || !bytes.Equal(want, got) {
			t.Fatalf("ECDH mismatch for k=%x u=%x: %x %v vs %x %v", k, u, got, errG, want, errW)
		}
	}
}

// Every one of the small-order points gives an all-zero secret, which X25519
// rejects. These are the u-coordinates of points of order 1, 2, 4 and 8
// and their non-canonical twins.
func TestLowOrderPoints(t *testing.T) {
	low := []string{
		"0000000000000000000000000000000000000000000000000000000000000000",
		"0100000000000000000000000000000000000000000000000000000000000000",
		"e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
		"5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
		"ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
		"edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
		"eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
	}
	k := [32]byte{1, 2, 3}
	for _, l := range low {
		if _, err := X25519(k[:], h32(l)[:]); err != ErrLowOrder {
			t.Fatalf("low-order point %s not rejected: %v", l, err)
		}
	}
	if _, err := X25519(k[:5], k[:]); err == nil {
		t.Fatal("short scalar accepted")
	}
}

func TestLeakyLadderAgrees(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 14))
	for i := 0; i < 200; i++ {
		var k [32]byte
		n := r.IntN(33)
		for j := 0; j < n; j++ {
			k[j] = byte(r.Uint32())
		}
		k[31] &= 0x7f
		want := Ladder(&k, &Basepoint, 255)
		got := LeakyLadder(&k, &Basepoint)
		if want != got {
			t.Fatalf("leaky ladder disagrees for %x", k)
		}
	}
}

func BenchmarkScalarMult(b *testing.B) {
	k := Basepoint
	u := Basepoint
	k[5] = 77
	for i := 0; i < b.N; i++ {
		u = ScalarMult(&k, &u)
	}
}

func BenchmarkPublicKeyEdwards(b *testing.B) {
	k := Basepoint
	k[5] = 77
	for i := 0; i < b.N; i++ {
		k = PublicKey(&k)
	}
}

func BenchmarkPublicKeyLadder(b *testing.B) {
	k := Basepoint
	k[5] = 77
	for i := 0; i < b.N; i++ {
		k = PublicKeyLadder(&k)
	}
}

func BenchmarkStdlibECDH(b *testing.B) {
	c := ecdh.X25519()
	k := make([]byte, 32)
	k[5] = 77
	priv, _ := c.NewPrivateKey(k)
	pub := priv.PublicKey()
	for i := 0; i < b.N; i++ {
		priv.ECDH(pub)
	}
}
