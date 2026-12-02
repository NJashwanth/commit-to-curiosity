package bitio

import (
	"bytes"
	"errors"
	"io"
	"math/rand"
	"testing"
)

func TestWriterLSBFirst(t *testing.T) {
	var buf bytes.Buffer
	w := NewWriter(&buf)
	w.WriteBits(1, 1)    // bit 0
	w.WriteBits(0b10, 2) // bits 1-2
	w.WriteBits(0x1f, 5) // bits 3-7
	w.WriteBits(0xab, 8)
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	want := []byte{0b11111101, 0xab}
	if !bytes.Equal(buf.Bytes(), want) {
		t.Fatalf("got %08b want %08b", buf.Bytes(), want)
	}
	if w.BitsWritten() != 16 {
		t.Fatalf("BitsWritten = %d", w.BitsWritten())
	}
}

func TestAlignAndBytes(t *testing.T) {
	var buf bytes.Buffer
	w := NewWriter(&buf)
	w.WriteBits(0b101, 3)
	if err := w.WriteBytes([]byte{1}); !errors.Is(err, ErrNotAligned) {
		t.Fatalf("want ErrNotAligned, got %v", err)
	}
	w.AlignToByte()
	if !w.Aligned() {
		t.Fatal("not aligned after AlignToByte")
	}
	w.AlignToByte() // no-op
	if err := w.WriteBytes([]byte{0xde, 0xad}); err != nil {
		t.Fatal(err)
	}
	big := bytes.Repeat([]byte{7}, writeBufSize*2)
	if err := w.WriteBytes(big); err != nil {
		t.Fatal(err)
	}
	w.WriteBits(0x3, 2)
	w.AlignToByte()
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	got := buf.Bytes()
	if got[0] != 0b101 || got[1] != 0xde || got[2] != 0xad || len(got) != 3+len(big)+1 || got[len(got)-1] != 3 {
		t.Fatalf("unexpected output prefix %x len %d", got[:4], len(got))
	}
	if !bytes.Equal(got[3:3+len(big)], big) {
		t.Fatal("large aligned write corrupted")
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("boom") }

func TestWriterError(t *testing.T) {
	w := NewWriter(failWriter{})
	for i := 0; i < writeBufSize; i++ {
		w.WriteBits(0xffffffff, 32)
	}
	if w.Err() == nil {
		t.Fatal("expected error")
	}
	if err := w.Flush(); err == nil {
		t.Fatal("Flush should report error")
	}
	w2 := NewWriter(failWriter{})
	if err := w2.WriteBytes(make([]byte, writeBufSize*2)); err == nil {
		t.Fatal("WriteBytes should report error")
	}
}

func TestRoundTripRandomFields(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	type field struct {
		v uint32
		n uint
	}
	var fields []field
	var buf bytes.Buffer
	w := NewWriter(&buf)
	for i := 0; i < 20000; i++ {
		n := uint(rng.Intn(32) + 1)
		v := rng.Uint32() & (1<<n - 1)
		fields = append(fields, field{v, n})
		w.WriteBits(v, n)
	}
	w.AlignToByte()
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	r := NewReader(bytes.NewReader(buf.Bytes()))
	for i, f := range fields {
		got, err := r.ReadBits(f.n)
		if err != nil {
			t.Fatal(err)
		}
		if got != f.v {
			t.Fatalf("field %d: got %x want %x (%d bits)", i, got, f.v, f.n)
		}
	}
}

func TestReaderPeekAtEOF(t *testing.T) {
	r := NewReader(bytes.NewReader([]byte{0xff}))
	v, avail := r.Peek(15)
	if avail != 8 || v != 0xff {
		t.Fatalf("Peek = %x,%d", v, avail)
	}
	r.Consume(3)
	if _, err := r.ReadBits(6); err != io.ErrUnexpectedEOF {
		t.Fatalf("want ErrUnexpectedEOF, got %v", err)
	}
	if r.BitsRead() != 3 {
		t.Fatalf("BitsRead = %d", r.BitsRead())
	}
}

func TestReaderBytesAfterBits(t *testing.T) {
	// 3 bits, then aligned bytes; the reader must hand back bytes it
	// already pulled into its bit buffer.
	r := NewReader(bytes.NewReader([]byte{0x05, 0x11, 0x22, 0x33}))
	if v, _ := r.ReadBits(3); v != 5 {
		t.Fatalf("got %d", v)
	}
	if _, err := r.ReadByte(); !errors.Is(err, ErrNotAligned) {
		t.Fatalf("want ErrNotAligned, got %v", err)
	}
	r.Peek(20) // pulls two more bytes into the buffer
	r.AlignToByte()
	p := make([]byte, 5)
	n, err := r.Read(p)
	if err != nil || n != 3 || !bytes.Equal(p[:3], []byte{0x11, 0x22, 0x33}) {
		t.Fatalf("Read = %d %v %x", n, err, p)
	}
	if _, err := r.ReadByte(); err != io.EOF {
		t.Fatalf("want EOF, got %v", err)
	}
	if n, err := r.Read(p); n != 0 || err != io.EOF {
		t.Fatalf("Read at EOF = %d %v", n, err)
	}
	if r.Err() != nil {
		t.Fatal(r.Err())
	}
}

type errReader struct{ n int }

func (e *errReader) Read(p []byte) (int, error) {
	if e.n == 0 {
		return 0, errors.New("disk on fire")
	}
	e.n--
	p[0] = 0xaa
	return 1, nil
}

func TestReaderUnderlyingError(t *testing.T) {
	r := NewReader(&errReader{n: 1})
	if _, err := r.ReadBits(16); err == nil || err == io.ErrUnexpectedEOF {
		t.Fatalf("want underlying error, got %v", err)
	}
	if r.Err() == nil {
		t.Fatal("Err() should be set")
	}
	r2 := NewReader(&errReader{n: 0})
	if _, err := r2.ReadByte(); err == nil || err == io.EOF {
		t.Fatalf("want underlying error, got %v", err)
	}
	if _, err := r2.ReadByte(); err == nil || err == io.EOF {
		t.Fatalf("sticky error expected, got %v", err)
	}
}
