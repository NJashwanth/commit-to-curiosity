package bitio

import (
	"bytes"
	"math/rand"
	"testing"
)

func TestRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var w Writer
	type item struct {
		n uint
		v uint32
	}
	var items []item
	for i := 0; i < 5000; i++ {
		n := uint(rng.Intn(33))
		v := rng.Uint32()
		if n < 32 {
			v &= 1<<n - 1
		}
		items = append(items, item{n, v})
		w.WriteBits(n, v)
	}
	total := w.Len()
	r := NewReader(w.Bytes())
	for i, it := range items {
		got, err := r.ReadBits(it.n)
		if err != nil || got != it.v {
			t.Fatalf("item %d: got %x want %x (n=%d) err=%v", i, got, it.v, it.n, err)
		}
	}
	if r.Pos() != total {
		t.Fatalf("pos %d want %d", r.Pos(), total)
	}
}

func TestBitOrder(t *testing.T) {
	var w Writer
	w.WriteBits(3, 5) // 101
	w.WriteBit(true)
	w.WriteBit(false)
	w.WriteByte(0xFF)
	w.WriteUint32(0x01020304)
	b := w.Bytes()
	// 10110 11111111 ... = 1011 0111 1111 1000 ...
	if b[0] != 0xB7 || b[1] != 0xF8 {
		t.Fatalf("%x", b)
	}
	if w.Len() != 3+1+1+8+32 {
		t.Fatal("len")
	}
	w.Flush()
	if w.Len() != 48 {
		t.Fatalf("flush len %d", w.Len())
	}
	w.Reset()
	if w.Len() != 0 {
		t.Fatal("reset")
	}
}

func TestAppendBits(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for trial := 0; trial < 50; trial++ {
		var whole, a, b Writer
		for i := 0; i < rng.Intn(40); i++ {
			n, v := uint(rng.Intn(17)), uint32(rng.Intn(1<<16))
			whole.WriteBits(n, v)
			a.WriteBits(n, v)
		}
		for i := 0; i < rng.Intn(40); i++ {
			n, v := uint(rng.Intn(17)), uint32(rng.Intn(1<<16))
			whole.WriteBits(n, v)
			b.WriteBits(n, v)
		}
		a.AppendBits(&b)
		if !bytes.Equal(a.Bytes(), whole.Bytes()) || a.Len() != whole.Len() {
			t.Fatal("append differs")
		}
	}
}

func TestReaderEdges(t *testing.T) {
	r := NewReader([]byte{0xA5, 0x0F})
	if b, _ := r.ReadBit(); !b {
		t.Fatal("bit")
	}
	v, n := r.Peek32()
	if n != 15 || v>>17 != 0x250F&0x7FFF {
		t.Fatalf("peek %x %d", v, n)
	}
	r.AlignToByte()
	if r.Pos() != 8 {
		t.Fatal("align")
	}
	r.Skip(4)
	if v, _ := r.ReadBits(4); v != 0xF {
		t.Fatal("skip")
	}
	if _, err := r.ReadBits(1); err != ErrUnexpectedEOF {
		t.Fatal("eof")
	}
	if _, err := r.ReadBit(); err != ErrUnexpectedEOF {
		t.Fatal("eof bit")
	}
	r2 := NewReaderAt([]byte{0x80}, 0)
	if b, _ := r2.ReadBit(); !b || r2.BitsLeft() != 7 {
		t.Fatal("at")
	}
}
