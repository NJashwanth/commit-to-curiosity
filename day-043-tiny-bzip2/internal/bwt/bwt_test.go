package bwt

import (
	"bytes"
	"math/rand"
	"sort"
	"testing"
)

func naiveSA(s []byte) []int32 {
	sa := make([]int32, len(s))
	for i := range sa {
		sa[i] = int32(i)
	}
	sort.Slice(sa, func(a, b int) bool { return bytes.Compare(s[sa[a]:], s[sa[b]:]) < 0 })
	return sa
}

func gen(rng *rand.Rand) []byte {
	n := rng.Intn(300)
	alpha := 1 + rng.Intn(4)
	if rng.Intn(4) == 0 {
		alpha = 256
	}
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(rng.Intn(alpha))
	}
	if rng.Intn(3) == 0 && n > 0 {
		// Make it periodic.
		unit := b[:1+rng.Intn(min(n, 7))]
		b = bytes.Repeat(unit, 1+rng.Intn(20))
	}
	return b
}

func TestSuffixArray(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 3000; trial++ {
		s := gen(rng)
		got := SuffixArray(s)
		want := naiveSA(s)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%q: got %v want %v", s, got, want)
			}
		}
	}
}

func TestPeriod(t *testing.T) {
	cases := map[string]int{"": 0, "a": 1, "aaaa": 1, "abab": 2, "ababa": 5, "abcabc": 3, "abcab": 5, "xyzxyxyzxy": 5}
	for s, p := range cases {
		if got := Period([]byte(s)); got != p {
			t.Fatalf("%q: %d want %d", s, got, p)
		}
	}
}

func rot(s []byte, i int) []byte { return append(append([]byte{}, s[i:]...), s[:i]...) }

func TestRotationsSortedAndTieOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	for trial := 0; trial < 3000; trial++ {
		s := gen(rng)
		ptr, orig := Rotations(s)
		if len(ptr) != len(s) {
			t.Fatal("length")
		}
		seen := make([]bool, len(s))
		for i, p := range ptr {
			seen[p] = true
			if i > 0 {
				c := bytes.Compare(rot(s, int(ptr[i-1])), rot(s, int(p)))
				if c > 0 || (c == 0 && ptr[i-1] < p) {
					t.Fatalf("%q: order at %d", s, i)
				}
			}
		}
		for _, ok := range seen {
			if !ok {
				t.Fatal("not a permutation")
			}
		}
		if len(s) > 0 && ptr[orig] != 0 {
			t.Fatal("origPtr")
		}
	}
}

func TestTransformRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	for trial := 0; trial < 2000; trial++ {
		s := gen(rng)
		last, orig := Transform(s)
		if !bytes.Equal(Inverse(last, orig), s) {
			t.Fatalf("%q", s)
		}
	}
	last, orig := Transform([]byte("banana"))
	if string(last) != "nnbaaa" || orig != 3 {
		t.Fatalf("%q %d", last, orig)
	}
	if Inverse(nil, 0) != nil {
		t.Fatal("empty")
	}
	if p, o := Rotations(nil); p != nil || o != 0 {
		t.Fatal("empty rotations")
	}
}

func BenchmarkRotations900k(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	s := make([]byte, 900000)
	for i := range s {
		s[i] = byte('a' + rng.Intn(20))
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Rotations(s)
	}
}

func TestFallbackSortIsAValidOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	for trial := 0; trial < 3000; trial++ {
		s := gen(rng)
		if trial%3 == 0 && len(s) < 2000 {
			s = bytes.Repeat(s, 2+rng.Intn(30))
		}
		ptr, orig := FallbackSort(s)
		ref, _ := Rotations(s)
		if len(ptr) != len(s) {
			t.Fatal("length")
		}
		// Rotations are equal exactly when their starts agree modulo the
		// period, so comparing residues checks the order without copying.
		p := int32(Period(s))
		for i := range ptr {
			if ptr[i]%p != ref[i]%p {
				t.Fatalf("%q: rotation %d differs", s, i)
			}
		}
		if len(s) > 0 && ptr[orig] != 0 {
			t.Fatal("origPtr")
		}
	}
	if p, o := FallbackSort(nil); p != nil || o != 0 {
		t.Fatal("empty")
	}
}
