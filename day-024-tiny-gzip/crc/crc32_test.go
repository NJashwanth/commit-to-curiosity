package crc

import (
	"hash/crc32"
	"math/rand"
	"testing"
)

func TestKnownValues(t *testing.T) {
	cases := map[string]uint32{
		"":          0,
		"a":         0xe8b7be43,
		"123456789": 0xcbf43926,
		"The quick brown fox jumps over the lazy dog": 0x414fa339,
	}
	for in, want := range cases {
		if got := Checksum([]byte(in)); got != want {
			t.Errorf("Checksum(%q) = %08x want %08x", in, got, want)
		}
	}
}

func TestMatchesHashCRC32(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for n := 0; n < 300; n++ {
		p := make([]byte, n*7)
		rng.Read(p)
		if got, want := Checksum(p), crc32.ChecksumIEEE(p); got != want {
			t.Fatalf("len %d: got %08x want %08x", len(p), got, want)
		}
	}
}

func TestIncremental(t *testing.T) {
	p := make([]byte, 100000)
	rand.New(rand.NewSource(3)).Read(p)
	var d Digest
	for i := 0; i < len(p); {
		n := (i*31)%997 + 1
		if i+n > len(p) {
			n = len(p) - i
		}
		d.Write(p[i : i+n])
		i += n
	}
	if d.Sum != crc32.ChecksumIEEE(p) || d.Size != int64(len(p)) {
		t.Fatalf("digest %08x/%d", d.Sum, d.Size)
	}
}

func BenchmarkUpdate(b *testing.B) {
	p := make([]byte, 1<<20)
	b.SetBytes(int64(len(p)))
	for i := 0; i < b.N; i++ {
		Update(0, p)
	}
}
