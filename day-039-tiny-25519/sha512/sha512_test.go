package sha512

import (
	stdsha "crypto/sha512"
	"encoding/hex"
	"hash"
	"math/big"
	"math/rand/v2"
	"strings"
	"testing"
)

var _ hash.Hash = (*Digest)(nil)

// FIPS 180-4 examples.
func TestKnownAnswers(t *testing.T) {
	cases := map[string]string{
		"":    "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e",
		"abc": "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
		"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu": "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909",
	}
	for in, want := range cases {
		got := Sum512([]byte(in))
		if hex.EncodeToString(got[:]) != want {
			t.Fatalf("%q: got %x", in, got)
		}
	}
	// One million 'a's, written in uneven pieces.
	d := New()
	s := strings.Repeat("a", 1000)
	for i := 0; i < 1000; i++ {
		d.Write([]byte(s[:i%7]))
		d.Write([]byte(s[i%7:]))
	}
	if hex.EncodeToString(d.Sum(nil)) != "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973ebde0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b" {
		t.Fatal("million a")
	}
}

// Every length from 0 to 600 crosses the padding boundaries at 111/112 and
// 239/240 bytes; random lengths and split points check streaming.
func TestAgainstCryptoSHA512(t *testing.T) {
	r := rand.New(rand.NewPCG(21, 22))
	for n := 0; n < 3000; n++ {
		size := n
		if n > 600 {
			size = r.IntN(5000)
		}
		msg := make([]byte, size)
		for i := range msg {
			msg[i] = byte(r.Uint32())
		}
		want := stdsha.Sum512(msg)
		cut := 0
		if size > 0 {
			cut = r.IntN(size + 1)
		}
		d := New()
		d.Write(msg[:cut])
		mid := d.Sum(nil) // Sum must not disturb the state
		d.Write(msg[cut:])
		got := d.Sum(nil)
		if string(got) != string(want[:]) {
			t.Fatalf("length %d split %d mismatch", size, cut)
		}
		if w := stdsha.Sum512(msg[:cut]); string(mid) != string(w[:]) {
			t.Fatalf("mid-sum at %d mismatch", cut)
		}
	}
	d := New()
	if d.Size() != 64 || d.BlockSize() != 128 {
		t.Fatal("sizes")
	}
}

// The round constants and IV are the fractional parts of cube and square
// roots of primes, recomputed here with math/big.
func TestConstants(t *testing.T) {
	primes := []int64{}
	for n := int64(2); len(primes) < 80; n++ {
		if big.NewInt(n).ProbablyPrime(20) {
			primes = append(primes, n)
		}
	}
	frac := func(p int64, root int) uint64 {
		// floor(p^(1/root) * 2^64) mod 2^64, by integer root of p * 2^(64*root).
		x := new(big.Int).Lsh(big.NewInt(p), uint(64*root))
		lo, hi := big.NewInt(0), new(big.Int).Lsh(big.NewInt(1), 200)
		for lo.Cmp(hi) < 0 {
			mid := new(big.Int).Add(lo, hi)
			mid.Add(mid, big.NewInt(1)).Rsh(mid, 1)
			if new(big.Int).Exp(mid, big.NewInt(int64(root)), nil).Cmp(x) <= 0 {
				lo = mid
			} else {
				hi = mid.Sub(mid, big.NewInt(1))
			}
		}
		return lo.Uint64()
	}
	for i, p := range primes {
		if frac(p, 3) != k[i] {
			t.Fatalf("k[%d] wrong", i)
		}
		if i < 8 && frac(p, 2) != iv[i] {
			t.Fatalf("iv[%d] wrong", i)
		}
	}
}

func BenchmarkSum512_1K(b *testing.B) {
	msg := make([]byte, 1024)
	b.SetBytes(1024)
	for i := 0; i < b.N; i++ {
		Sum512(msg)
	}
}

func BenchmarkStdlibSum512_1K(b *testing.B) {
	msg := make([]byte, 1024)
	b.SetBytes(1024)
	for i := 0; i < b.N; i++ {
		stdsha.Sum512(msg)
	}
}
