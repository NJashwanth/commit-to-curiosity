package bz

import (
	"bytes"
	"testing"

	"tinybzip2/internal/bwt"
	"tinybzip2/internal/crc"
)

// undoRLE1Plain reverses the first stage on its own (no BWT).
func undoRLE1Plain(b []byte) []byte {
	n := len(b)
	tt := make([]uint32, n)
	for i := range tt {
		tt[i] = uint32(b[i]) | uint32((i+1)%n)<<8
	}
	if n == 0 {
		return nil
	}
	return undoRLE1(nil, tt, n-1, false)
}

func TestSplitBlocksRoundTrip(t *testing.T) {
	for _, s := range corpus(t, true) {
		for _, level := range []int{1, 2, 9} {
			blocks := splitBlocks(s.data, level)
			var back []byte
			total := 0
			for i, b := range blocks {
				if len(b.data) > 100000*level-19+4 {
					t.Fatalf("%s: block %d has %d bytes", s.name, i, len(b.data))
				}
				if i < len(blocks)-1 && len(b.data) < 100000*level-19 {
					t.Fatalf("%s: early block end", s.name)
				}
				part := undoRLE1Plain(b.data)
				if crc.Checksum(part) != b.crc || len(part) != b.inLen {
					t.Fatalf("%s: block %d crc or length", s.name, i)
				}
				for _, c := range b.data {
					if !b.inUse[c] {
						t.Fatalf("%s: inUse missing %d", s.name, c)
					}
				}
				back = append(back, part...)
				total += b.inLen
			}
			if !bytes.Equal(back, s.data) || total != len(s.data) {
				t.Fatalf("%s -%d: round trip", s.name, level)
			}
		}
	}
}

func TestRLE1Shapes(t *testing.T) {
	cases := []struct{ in, out string }{
		{"", ""},
		{"abc", "abc"},
		{"aaa", "aaa"},
		{"aaaa", "aaaa\x00"},
		{"aaaaaaa", "aaaa\x03"},
		{string(bytes.Repeat([]byte("z"), 255)), "zzzz\xfb"},
		{string(bytes.Repeat([]byte("z"), 256)), "zzzz\xfbz"},
		{"aaaab", "aaaa\x00b"},
	}
	for _, c := range cases {
		blocks := splitBlocks([]byte(c.in), 9)
		got := ""
		for _, b := range blocks {
			got += string(b.data)
		}
		if got != c.out {
			t.Fatalf("%q: %q want %q", c.in, got, c.out)
		}
	}
}

// decodeMTF inverts mtfEncode.
func decodeMTF(r mtfResult) []byte {
	var yy [256]byte
	for i := range yy {
		yy[i] = byte(i)
	}
	var out []byte
	es, n := 0, 1
	for _, s := range r.syms {
		if s == runA || s == runB {
			es += int(s+1) * n
			n *= 2
			continue
		}
		for ; es > 0; es-- {
			out = append(out, r.unseq[yy[0]])
		}
		n = 1
		if int(s) == r.nInUse+1 {
			break
		}
		j := int(s) - 1
		v := yy[j]
		copy(yy[1:j+1], yy[:j])
		yy[0] = v
		out = append(out, r.unseq[v])
	}
	return out
}

func TestMTFRoundTrip(t *testing.T) {
	for _, s := range corpus(t, false) {
		for _, b := range splitBlocks(s.data, 9) {
			last, _ := bwt.Transform(b.data)
			r := mtfEncode(last, &b.inUse)
			if !bytes.Equal(decodeMTF(r), last) {
				t.Fatalf("%s: MTF round trip", s.name)
			}
			sum := int32(0)
			for _, f := range r.freq {
				sum += f
			}
			if int(sum) != len(r.syms) || r.syms[len(r.syms)-1] != uint16(r.nInUse+1) {
				t.Fatalf("%s: freq or EOB", s.name)
			}
		}
	}
	// A run of 5 zeros-positions: 5 = RUNA(1) + RUNB(2*2)... 5 in bijective
	// base 2 is digits 1,2 (1*1 + 2*2), i.e. RUNA RUNB.
	var inUse [256]bool
	inUse['a'], inUse['b'] = true, true
	r := mtfEncode([]byte("baaaaaa"), &inUse)
	// b at position 1 -> symbol 2; then a at position 1 -> symbol 2; then 5
	// more a's -> RUNA RUNB; then EOB = 3.
	want := []uint16{2, 2, runA, runB, 3}
	if len(r.syms) != len(want) {
		t.Fatalf("%v", r.syms)
	}
	for i := range want {
		if r.syms[i] != want[i] {
			t.Fatalf("%v", r.syms)
		}
	}
}
