package ed25519

import (
	"bufio"
	"bytes"
	"compress/gzip"
	stded "crypto/ed25519"
	"encoding/hex"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func unhex(s string) []byte {
	b, err := hex.DecodeString(s)
	if err != nil {
		panic(err)
	}
	return b
}

// RFC 8032 section 7.1, tests 1 to 3.
func TestRFC8032Vectors(t *testing.T) {
	vecs := []struct{ seed, pub, msg, sig string }{
		{"9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
			"d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
			"e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"},
		{"4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
			"3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
			"92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"},
		{"c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
			"fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
			"6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"},
	}
	for i, v := range vecs {
		priv := NewKeyFromSeed(unhex(v.seed))
		if hex.EncodeToString(priv.Public()) != v.pub {
			t.Fatalf("vector %d public key %x", i+1, priv.Public())
		}
		sig := Sign(priv, unhex(v.msg))
		if hex.EncodeToString(sig) != v.sig {
			t.Fatalf("vector %d signature %x", i+1, sig)
		}
		for _, o := range []Options{Go, RFC8032, ZIP215, Strict} {
			if err := VerifyWithOptions(priv.Public(), unhex(v.msg), sig, o); err != nil {
				t.Fatalf("vector %d does not verify under %s: %v", i+1, o.Name, err)
			}
		}
	}
}

// The SUPERCOP vectors that Go ships in its own source tree.
func TestSUPERCOPVectors(t *testing.T) {
	path := filepath.Join(runtime.GOROOT(), "src", "crypto", "ed25519", "testdata", "sign.input.gz")
	f, err := os.Open(path)
	if err != nil {
		t.Skip("Go source tree not found:", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(gz)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	n := 0
	for sc.Scan() {
		parts := strings.Split(sc.Text(), ":")
		if len(parts) != 5 {
			t.Fatal("bad line")
		}
		seed := unhex(parts[0])[:32]
		pub := unhex(parts[1])
		msg := unhex(parts[2])
		sig := unhex(parts[3])[:64]
		priv := NewKeyFromSeed(seed)
		if !bytes.Equal(priv.Public(), pub) {
			t.Fatalf("line %d public key", n)
		}
		if got := Sign(priv, msg); !bytes.Equal(got, sig) {
			t.Fatalf("line %d signature", n)
		}
		if !Verify(pub, msg, sig) {
			t.Fatalf("line %d does not verify", n)
		}
		n++
	}
	if n < 100 {
		t.Fatalf("only %d vectors", n)
	}
	t.Logf("%d SUPERCOP vectors", n)
}

// Random keys and messages: keys and signatures must be byte-identical to
// crypto/ed25519, and tampered signatures must be judged the same way.
func TestAgainstCryptoEd25519(t *testing.T) {
	r := rand.New(rand.NewPCG(51, 52))
	for i := 0; i < 2000; i++ {
		seed := make([]byte, 32)
		for j := range seed {
			seed[j] = byte(r.Uint32())
		}
		msg := make([]byte, r.IntN(300))
		for j := range msg {
			msg[j] = byte(r.Uint32())
		}
		priv := NewKeyFromSeed(seed)
		want := stded.NewKeyFromSeed(seed)
		if !bytes.Equal(priv, want) {
			t.Fatal("key mismatch")
		}
		sig := Sign(priv, msg)
		if !bytes.Equal(sig, stded.Sign(want, msg)) {
			t.Fatal("signature mismatch")
		}
		// Flip one random bit somewhere in pub, msg or sig.
		pub, m, s := append([]byte{}, priv.Public()...), append([]byte{}, msg...), append([]byte{}, sig...)
		switch r.IntN(4) {
		case 0:
			pub[r.IntN(32)] ^= 1 << r.IntN(8)
		case 1:
			if len(m) > 0 {
				m[r.IntN(len(m))] ^= 1 << r.IntN(8)
			}
		case 2:
			s[r.IntN(64)] ^= 1 << r.IntN(8)
		}
		if Verify(pub, m, s) != stded.Verify(pub, m, s) {
			t.Fatalf("verdict differs from crypto/ed25519 on case %d", i)
		}
	}
	if Verify(make([]byte, 31), nil, make([]byte, 64)) {
		t.Fatal("short key")
	}
}

func TestKeyHelpers(t *testing.T) {
	seed := bytes.Repeat([]byte{7}, 32)
	priv := NewKeyFromSeed(seed)
	if !bytes.Equal(priv.Seed(), seed) || len(priv.Public()) != 32 {
		t.Fatal("helpers")
	}
	mustPanic(t, func() { NewKeyFromSeed(seed[:5]) })
	mustPanic(t, func() { Sign(priv[:10], nil) })
}

func mustPanic(t *testing.T, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	f()
}

func TestBatch(t *testing.T) {
	r := rand.New(rand.NewPCG(53, 54))
	n := 40
	pubs := make([]PublicKey, n)
	msgs := make([][]byte, n)
	sigs := make([][]byte, n)
	for i := 0; i < n; i++ {
		seed := make([]byte, 32)
		for j := range seed {
			seed[j] = byte(r.Uint32())
		}
		priv := NewKeyFromSeed(seed)
		pubs[i] = priv.Public()
		msgs[i] = []byte{byte(i), 1, 2, 3}
		sigs[i] = Sign(priv, msgs[i])
	}
	ok, err := VerifyBatch(pubs, msgs, sigs, ZIP215, nil)
	if !ok || err != nil {
		t.Fatal("valid batch rejected")
	}
	bad := append([]byte{}, sigs[17]...)
	bad[40] ^= 4
	sigs[17] = bad
	if ok, _ := VerifyBatch(pubs, msgs, sigs, ZIP215, nil); ok {
		t.Fatal("bad batch accepted")
	}
	if _, err := VerifyBatch(pubs, msgs[:3], sigs, ZIP215, nil); err != ErrBatchMismatch {
		t.Fatal("length mismatch")
	}
	if _, err := VerifyBatch(pubs[:1], msgs[:1], sigs[:1], ZIP215, bytes.NewReader(nil)); err == nil {
		t.Fatal("random source error not returned")
	}
	if ok, _ := VerifyBatch(nil, nil, nil, ZIP215, nil); !ok {
		t.Fatal("empty batch")
	}
	// A malformed member makes the batch fail.
	sigs[17] = make([]byte, 3)
	if ok, _ := VerifyBatch(pubs, msgs, sigs, ZIP215, nil); ok {
		t.Fatal("short signature in batch")
	}
}

func BenchmarkSign(b *testing.B) {
	priv := NewKeyFromSeed(make([]byte, 32))
	msg := []byte("hello")
	for i := 0; i < b.N; i++ {
		Sign(priv, msg)
	}
}

func BenchmarkVerify(b *testing.B) {
	priv := NewKeyFromSeed(make([]byte, 32))
	msg := []byte("hello")
	sig := Sign(priv, msg)
	for i := 0; i < b.N; i++ {
		Verify(priv.Public(), msg, sig)
	}
}

func BenchmarkStdlibSign(b *testing.B) {
	priv := stded.NewKeyFromSeed(make([]byte, 32))
	msg := []byte("hello")
	for i := 0; i < b.N; i++ {
		stded.Sign(priv, msg)
	}
}

func BenchmarkStdlibVerify(b *testing.B) {
	priv := stded.NewKeyFromSeed(make([]byte, 32))
	msg := []byte("hello")
	sig := stded.Sign(priv, msg)
	pub := priv.Public().(stded.PublicKey)
	for i := 0; i < b.N; i++ {
		stded.Verify(pub, msg, sig)
	}
}
