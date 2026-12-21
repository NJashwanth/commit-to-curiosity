package bz

import (
	"bytes"
	gobz "compress/bzip2"
	"io"
	"testing"
)

func TestDecodeBzip2Output(t *testing.T) {
	for _, s := range corpus(t, true) {
		for _, level := range []int{1, 9} {
			comp := refCompress(t, s.data, level)
			var blocks []BlockInfo
			d := Decoder{Info: func(b BlockInfo) { blocks = append(blocks, b) }}
			got, err := d.Decompress(comp)
			if err != nil {
				t.Fatalf("%s -%d: %v", s.name, level, err)
			}
			if !bytes.Equal(got, s.data) {
				t.Fatalf("%s -%d: wrong output", s.name, level)
			}
			// Section sizes add up and blocks tile the file.
			total := 32
			for _, b := range blocks {
				if b.HeaderBits+b.MapBits+b.SelectorBits+b.TableBits+b.DataBits != b.Bits {
					t.Fatalf("%s: sections %+v", s.name, b)
				}
				if b.BitOffset != total {
					t.Fatalf("%s: block at %d want %d", s.name, b.BitOffset, total)
				}
				total += b.Bits
			}
			if (total+48+32+7)/8 != len(comp) {
				t.Fatalf("%s: %d bits for %d bytes", s.name, total, len(comp))
			}
			// Go's own reader agrees.
			ref, err := io.ReadAll(gobz.NewReader(bytes.NewReader(comp)))
			if err != nil || !bytes.Equal(ref, got) {
				t.Fatalf("%s: compress/bzip2 disagrees: %v", s.name, err)
			}
		}
	}
}

func TestMultipleStreamsAndTrailingGarbage(t *testing.T) {
	a := refCompress(t, []byte("hello "), 9)
	b := refCompress(t, []byte("world"), 1)
	cat := append(append(append([]byte{}, a...), b...), "junk!"...)
	got, err := Decompress(cat)
	if err != nil || string(got) != "hello world" {
		t.Fatalf("%q %v", got, err)
	}
	// A second stream that is broken is an error.
	bad := append(append([]byte{}, a...), b[:len(b)-3]...)
	if _, err := Decompress(bad); err == nil {
		t.Fatal("truncated second stream accepted")
	}
}

func TestCorruptionIsDetected(t *testing.T) {
	var data []byte
	for _, s := range corpus(t, false) {
		if s.name == "print.go" {
			data = s.data
		}
	}
	comp := refCompress(t, data, 9)
	if _, err := Decompress([]byte("BZh0")); err != ErrHeader {
		t.Fatal("level 0")
	}
	if _, err := Decompress([]byte("xyz")); err != ErrHeader {
		t.Fatal("no header")
	}
	if _, err := Decompress(comp[:4]); err != ErrUnexpectedEO {
		t.Fatal("header only")
	}
	m := append([]byte{}, comp...)
	m[5] ^= 0xFF
	if _, err := Decompress(m); err != ErrMagic {
		t.Fatalf("magic: %v", err)
	}
	m = append([]byte{}, comp...)
	m[10] ^= 0x01 // stored CRC
	if _, err := Decompress(m); err != ErrBlockCRC {
		t.Fatalf("crc: %v", err)
	}
	m = append([]byte{}, comp...)
	m[len(m)-2] ^= 0x10 // combined CRC
	if _, err := Decompress(m); err != ErrStreamCRC {
		t.Fatalf("stream crc: %v", err)
	}
	// Lenient mode returns the data anyway.
	d := Decoder{Lenient: true}
	if got, err := d.Decompress(m); err != nil || !bytes.Equal(got, data) {
		t.Fatal("lenient")
	}
	// Flipping any bit, and cutting anywhere, must give an error, never a
	// panic or silent wrong output.
	var dd Decoder
	for i := 4; i < len(comp); i += 1 + len(comp)/300 {
		for _, bit := range []byte{1, 0x40} {
			m := append([]byte{}, comp...)
			m[i] ^= bit
			got, err := dd.Decompress(m)
			if err == nil && !bytes.Equal(got, data) {
				t.Fatalf("byte %d: silent corruption", i)
			}
		}
		if _, err := dd.Decompress(comp[:i]); err == nil {
			t.Fatalf("cut at %d accepted", i)
		}
	}
}

func TestUndoRLE1(t *testing.T) {
	// Build tt for an identity BWT: following the chain from origPtr reads
	// the input in order, so undoRLE1 sees exactly in.
	in := []byte{'a', 'a', 'a', 'a', 3, 'b', 'a', 'a', 'a', 'a', 0, 'a'}
	n := len(in)
	tt := make([]uint32, n)
	for i := 0; i < n; i++ {
		tt[i] = uint32(in[i]) | uint32((i+1)%n)<<8
	}
	tt[n-1] = uint32(in[n-1]) | 0<<8
	// tt[origPtr]>>8 is the first position read.
	got := undoRLE1(nil, append(tt[:0:0], tt...), n-1, false)
	if string(got) != "aaaaaaabaaaaa" {
		t.Fatalf("%q", got)
	}
	// Randomisation flips the low bit of byte rNums[0]-1 = 618 and so on.
	zeros := make([]byte, 2000)
	tt = make([]uint32, len(zeros))
	for i := range tt {
		tt[i] = uint32((i+1)%len(tt)) << 8
	}
	// Zeros with no runs: break runs with varied bytes instead.
	for i := range zeros {
		zeros[i] = byte(i%3) * 2
		tt[i] |= uint32(zeros[i])
	}
	got = undoRLE1(nil, tt, len(tt)-1, true)
	flips := 0
	for i := range got {
		if got[i] != zeros[i] {
			flips++
			if got[i] != zeros[i]^1 {
				t.Fatal("flip is not the low bit")
			}
		}
	}
	// The counter is loaded with rNums[k] and decremented before the test for
	// 1, so the first flip is at 619-2 and then the gaps are 720, 127, 481.
	for _, i := range []int{617, 1337, 1464, 1945} {
		if got[i] == zeros[i] {
			t.Fatalf("byte %d not flipped", i)
		}
	}
	if flips != 4 {
		t.Fatalf("flips %d", flips)
	}
}
