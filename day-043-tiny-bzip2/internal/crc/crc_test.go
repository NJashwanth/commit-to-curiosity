package crc

import "testing"

func TestKnownValues(t *testing.T) {
	// CRC-32/BZIP2 check value for "123456789".
	if got := Checksum([]byte("123456789")); got != 0xFC891918 {
		t.Fatalf("check value %08x", got)
	}
	if got := Checksum(nil); got != 0 {
		t.Fatalf("empty %08x", got)
	}
}

func TestIncremental(t *testing.T) {
	data := []byte("the quick brown fox jumps over the lazy dog")
	c := Init
	for _, b := range data {
		c = UpdateByte(c, b)
	}
	if Finish(c) != Checksum(data) {
		t.Fatal("byte-at-a-time differs")
	}
	run := Finish(UpdateRun(Init, 'x', 300))
	buf := make([]byte, 300)
	for i := range buf {
		buf[i] = 'x'
	}
	if run != Checksum(buf) {
		t.Fatal("run differs")
	}
}

func TestCombine(t *testing.T) {
	if Combine(0, 5) != 5 {
		t.Fatal("combine from zero")
	}
	if Combine(0x80000001, 0) != 3 {
		t.Fatal("rotate")
	}
}
