package main

import (
	"crypto/ecdh"
	stded "crypto/ed25519"
	stdsha "crypto/sha512"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"time"

	"tiny25519/ctcheck"
	"tiny25519/ed25519"
	"tiny25519/sha512"
	"tiny25519/x25519"
)

// nsPerOp times f: rounds of n calls, n doubling until a round takes a
// tenth of minTime, for at least minTime in all, and keeps the best round
// so a noisy neighbour on a shared machine counts against no one.
func nsPerOp(f func(), minTime time.Duration) float64 {
	f() // warm up tables and caches
	start := time.Now()
	best := 0.0
	n := 1
	for time.Since(start) < minTime || best == 0 {
		t0 := time.Now()
		for i := 0; i < n; i++ {
			f()
		}
		el := time.Since(t0)
		if v := float64(el.Nanoseconds()) / float64(n); best == 0 || v < best {
			best = v
		}
		if el < minTime/10 {
			n *= 2
		}
	}
	return best
}

func cmdBench(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	quick := fs.Bool("quick", false, "short runs (for tests)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	minTime := 3 * time.Second
	batches := []int{1, 8, 64, 256}
	if *quick {
		minTime = time.Millisecond
		batches = []int{1, 4}
	}

	seed := make([]byte, 32)
	seed[0] = 42
	msg := []byte("tiny-25519 benchmark message")
	priv := ed25519.NewKeyFromSeed(seed)
	sig := ed25519.Sign(priv, msg)
	spriv := stded.NewKeyFromSeed(seed)
	spub := spriv.Public().(stded.PublicKey)

	var k, u [32]byte
	copy(k[:], seed)
	u = x25519.PublicKey(&k)
	curve := ecdh.X25519()
	ek, _ := curve.NewPrivateKey(k[:])
	epub, _ := curve.NewPublicKey(u[:])
	kb := make([]byte, 1024)

	rows := []struct {
		name      string
		ours, std func()
	}{
		{"SHA-512, 1 KiB", func() { sha512.Sum512(kb) }, func() { stdsha.Sum512(kb) }},
		{"X25519 public key", func() { x25519.PublicKey(&k) }, func() { p, _ := curve.NewPrivateKey(k[:]); p.PublicKey() }},
		{"X25519 shared secret", func() { x25519.X25519(k[:], u[:]) }, func() { ek.ECDH(epub) }},
		{"Ed25519 key from seed", func() { ed25519.NewKeyFromSeed(seed) }, func() { stded.NewKeyFromSeed(seed) }},
		{"Ed25519 sign", func() { ed25519.Sign(priv, msg) }, func() { stded.Sign(spriv, msg) }},
		{"Ed25519 verify", func() { ed25519.Verify(priv.Public(), msg, sig) }, func() { stded.Verify(spub, msg, sig) }},
	}
	fmt.Fprintln(out, "| operation | tiny-25519 | Go stdlib | ratio |")
	fmt.Fprintln(out, "|---|---:|---:|---:|")
	for _, r := range rows {
		a := nsPerOp(r.ours, minTime)
		b := nsPerOp(r.std, minTime)
		fmt.Fprintf(out, "| %s | %s | %s | %.2fx |\n", r.name, fmtNs(a), fmtNs(b), a/b)
	}
	// Ladder versus Edwards table for X25519 public keys.
	lad := nsPerOp(func() { x25519.PublicKeyLadder(&k) }, minTime)
	fmt.Fprintf(out, "\nX25519 public key with the ladder on u = 9: %s (the Edwards table path is above)\n", fmtNs(lad))

	// Batch verification: cost per signature.
	fmt.Fprintln(out, "\n| batch size | per signature | speedup over single verify |")
	fmt.Fprintln(out, "|---:|---:|---:|")
	single := nsPerOp(func() { ed25519.VerifyWithOptions(priv.Public(), msg, sig, ed25519.ZIP215) }, minTime)
	r := rand.New(rand.NewPCG(1, 2))
	for _, n := range batches {
		pubs := make([]ed25519.PublicKey, n)
		msgs := make([][]byte, n)
		sigs := make([][]byte, n)
		for i := 0; i < n; i++ {
			s := make([]byte, 32)
			for j := range s {
				s[j] = byte(r.Uint32())
			}
			p := ed25519.NewKeyFromSeed(s)
			pubs[i], msgs[i] = p.Public(), []byte(fmt.Sprint("message ", i))
			sigs[i] = ed25519.Sign(p, msgs[i])
		}
		t := nsPerOp(func() { ed25519.VerifyBatch(pubs, msgs, sigs, ed25519.ZIP215, nil) }, minTime) / float64(n)
		fmt.Fprintf(out, "| %d | %s | %.2fx |\n", n, fmtNs(t), single/t)
	}
	return nil
}

func fmtNs(ns float64) string {
	if ns >= 1000 {
		return fmt.Sprintf("%.1f us", ns/1000)
	}
	return fmt.Sprintf("%.0f ns", ns)
}

func cmdTiming(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("timing", flag.ContinueOnError)
	n := fs.Int("n", 20000, "measurements per target")
	seed := fs.Uint64("seed", 7, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	fmt.Fprintln(out, "| target | class 0 mean | class 1 mean | t | t (cropped) | verdict |")
	fmt.Fprintln(out, "|---|---:|---:|---:|---:|---|")
	for _, t := range ctcheck.Targets() {
		r := ctcheck.Measure(t, *n, *seed)
		v := "no difference found"
		if r.Leaks() {
			v = "LEAKS"
		}
		fmt.Fprintf(out, "| %s | %s | %s | %.2f | %.2f | %s |\n", r.Name, fmtNs(r.Mean[0]), fmtNs(r.Mean[1]), r.T, r.TCropped, v)
	}
	return nil
}
