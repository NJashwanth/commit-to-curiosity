package bz

import (
	"bytes"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"testing"
)

type sample struct {
	name string
	data []byte
}

// corpus builds a mix of synthetic inputs chosen to hit bzip2's corner cases
// (empty, one byte, long runs, runs of exactly 4, every byte value, periodic
// blocks) and real text and binaries from the Go installation.
func corpus(t testing.TB, large bool) []sample {
	rng := rand.New(rand.NewSource(43))
	rnd := func(n, alpha int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Intn(alpha))
		}
		return b
	}
	var all []byte
	for i := 0; i < 256; i++ {
		all = append(all, byte(i))
	}
	s := []sample{
		{"empty", nil},
		{"one", []byte("x")},
		{"four", []byte("aaaa")},
		{"five", []byte("aaaaa")},
		{"run255", bytes.Repeat([]byte("a"), 255)},
		{"run256", bytes.Repeat([]byte("a"), 256)},
		{"zeros100k", make([]byte, 100000)},
		{"allbytes", all},
		{"allbytes-x100", bytes.Repeat(all, 100)},
		{"abab", bytes.Repeat([]byte("ab"), 5000)},
		{"runs-of-4", bytes.Repeat([]byte("aaaabbbbcccc"), 2000)},
		{"random", rnd(30000, 256)},
		{"dna", rnd(50000, 4)},
		{"binary-ish", rnd(20000, 2)},
	}
	// Mixed runs of random lengths.
	var mix []byte
	for len(mix) < 60000 {
		mix = append(mix, bytes.Repeat([]byte{byte(rng.Intn(6))}, 1+rng.Intn(600))...)
	}
	s = append(s, sample{"mixed-runs", mix})
	// Real files.
	goroot := runtime.GOROOT()
	var text []byte
	for _, f := range []string{"src/net/http/server.go", "src/runtime/proc.go", "src/fmt/print.go", "src/go/ast/ast.go"} {
		b, err := os.ReadFile(filepath.Join(goroot, f))
		if err == nil {
			s = append(s, sample{filepath.Base(f), b})
			text = append(text, b...)
		}
	}
	if b, err := os.ReadFile("/usr/bin/bzip2"); err == nil {
		s = append(s, sample{"bzip2-binary", b})
	}
	if large {
		// Several blocks at -1 and more than one at -9.
		matches, _ := filepath.Glob(filepath.Join(goroot, "src", "net", "http", "*.go"))
		sort.Strings(matches)
		var big []byte
		for _, m := range matches {
			b, _ := os.ReadFile(m)
			big = append(big, b...)
			if len(big) > 1300000 {
				break
			}
		}
		s = append(s, sample{"http-1.3MB", big})
	}
	return s
}

func haveBzip2(t testing.TB) string {
	p, err := exec.LookPath("bzip2")
	if err != nil {
		t.Skip("bzip2 not installed")
	}
	return p
}

// refCompress runs the real bzip2 at the given level.
func refCompress(t testing.TB, data []byte, level int) []byte {
	cmd := exec.Command(haveBzip2(t), "-c", "-"+string(rune('0'+level)))
	cmd.Stdin = bytes.NewReader(data)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("bzip2: %v", err)
	}
	return out
}

// refDecompress runs the real bzip2 -d.
func refDecompress(t testing.TB, data []byte) ([]byte, error) {
	cmd := exec.Command(haveBzip2(t), "-d", "-c")
	cmd.Stdin = bytes.NewReader(data)
	return cmd.Output()
}
