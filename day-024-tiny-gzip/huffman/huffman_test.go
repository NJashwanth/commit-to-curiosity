package huffman

import (
	"bytes"
	"container/heap"
	"errors"
	"io"
	"math/rand"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
)

// kraft returns sum(2^-len) scaled by 2^maxBits.
func kraft(lengths []uint8, maxBits int) int {
	s := 0
	for _, l := range lengths {
		if l > 0 {
			s += 1 << (maxBits - int(l))
		}
	}
	return s
}

// plain Huffman cost via a heap, as a reference for the unlimited case.
type ints []int64

func (h ints) Len() int           { return len(h) }
func (h ints) Less(i, j int) bool { return h[i] < h[j] }
func (h ints) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *ints) Push(x any)        { *h = append(*h, x.(int64)) }
func (h *ints) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

func huffmanCost(freqs []int) int64 {
	h := &ints{}
	for _, f := range freqs {
		if f > 0 {
			*h = append(*h, int64(f))
		}
	}
	heap.Init(h)
	var cost int64
	for h.Len() > 1 {
		a, b := heap.Pop(h).(int64), heap.Pop(h).(int64)
		cost += a + b
		heap.Push(h, a+b)
	}
	return cost
}

func TestLengthsSmallCases(t *testing.T) {
	if l := Lengths([]int{0, 0, 0}, 15); kraft(l, 15) != 0 {
		t.Fatalf("empty: %v", l)
	}
	if l := Lengths([]int{0, 5, 0}, 15); l[1] != 1 || l[0] != 0 {
		t.Fatalf("single: %v", l)
	}
	if l := Lengths([]int{3, 3}, 15); l[0] != 1 || l[1] != 1 {
		t.Fatalf("pair: %v", l)
	}
	// Classic example: frequencies 1,1,2,4,8 give lengths 4,4,3,2,1.
	l := Lengths([]int{1, 1, 2, 4, 8}, 15)
	want := []uint8{4, 4, 3, 2, 1}
	if !bytes.Equal(l, want) {
		t.Fatalf("got %v want %v", l, want)
	}
}

func TestLengthsOptimalWhenUnlimited(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for trial := 0; trial < 200; trial++ {
		n := rng.Intn(40) + 2
		freqs := make([]int, n)
		for i := range freqs {
			if rng.Intn(5) > 0 {
				freqs[i] = rng.Intn(1000) + 1
			}
		}
		l := Lengths(freqs, 15)
		used := 0
		for _, f := range freqs {
			if f > 0 {
				used++
			}
		}
		if used < 2 {
			continue
		}
		if k := kraft(l, 15); k != 1<<15 {
			t.Fatalf("trial %d: code not complete, kraft=%d", trial, k)
		}
		if got, want := Cost(freqs, l), huffmanCost(freqs); got != want {
			t.Fatalf("trial %d: cost %d, Huffman %d", trial, got, want)
		}
	}
}

func TestLengthLimiting(t *testing.T) {
	// Fibonacci frequencies force a maximally skewed tree (depth n-1).
	freqs := make([]int, 30)
	a, b := 1, 1
	for i := range freqs {
		freqs[i] = a
		a, b = b, a+b
	}
	for _, maxBits := range []int{7, 9, 15} {
		l := Lengths(freqs, maxBits)
		for s, x := range l {
			if int(x) > maxBits || x == 0 {
				t.Fatalf("maxBits %d: symbol %d has length %d", maxBits, s, x)
			}
		}
		if k := kraft(l, maxBits); k != 1<<maxBits {
			t.Fatalf("maxBits %d: kraft %d", maxBits, k)
		}
	}
	// Limited cost is never better than unlimited, and the 15-bit result
	// beats a flat 5-bit code.
	if Cost(freqs, Lengths(freqs, 15)) < huffmanCost(freqs) {
		t.Fatal("limited code cheaper than optimal")
	}
	flat := make([]uint8, 30)
	for i := range flat {
		flat[i] = 5
	}
	if Cost(freqs, Lengths(freqs, 15)) >= Cost(freqs, flat) {
		t.Fatal("limited code should beat a flat code")
	}
}

func TestLengthsTooManySymbols(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	freqs := make([]int, 300)
	for i := range freqs {
		freqs[i] = 1
	}
	Lengths(freqs, 7)
}

func TestCanonicalRFCExample(t *testing.T) {
	// RFC 1951 3.2.2: lengths (3,3,3,3,3,2,4,4) for A..H.
	codes := Canonical([]uint8{3, 3, 3, 3, 3, 2, 4, 4})
	want := []uint16{0b010, 0b011, 0b100, 0b101, 0b110, 0b00, 0b1110, 0b1111}
	for i := range want {
		if codes[i] != want[i] {
			t.Fatalf("code %d = %b want %b", i, codes[i], want[i])
		}
	}
	if Reverse(0b1110, 4) != 0b0111 || Reverse(1, 1) != 1 {
		t.Fatal("Reverse wrong")
	}
}

func encodeSymbols(t *testing.T, lengths []uint8, syms []int) []byte {
	t.Helper()
	enc := NewEncoder(lengths)
	var buf bytes.Buffer
	w := bitio.NewWriter(&buf)
	for _, s := range syms {
		w.WriteBits(uint32(enc.Codes[s]), uint(enc.Lengths[s]))
	}
	w.AlignToByte()
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestDecoderRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for trial := 0; trial < 50; trial++ {
		n := rng.Intn(286) + 2
		freqs := make([]int, n)
		for i := range freqs {
			// Skewed so some codes are long enough for second-level tables.
			freqs[i] = 1 + int(rng.ExpFloat64()*float64(rng.Intn(5000)+1))
		}
		lengths := Lengths(freqs, 15)
		d, err := NewDecoder(lengths)
		if err != nil {
			t.Fatal(err)
		}
		syms := make([]int, 3000)
		for i := range syms {
			syms[i] = rng.Intn(n)
		}
		data := encodeSymbols(t, lengths, syms)
		r := bitio.NewReader(bytes.NewReader(data))
		for i, want := range syms {
			got, err := d.Decode(r)
			if err != nil || got != want {
				t.Fatalf("trial %d sym %d: got %d,%v want %d", trial, i, got, err, want)
			}
		}
		if d.Symbols() != n || d.MaxLen() == 0 {
			t.Fatal("bad decoder stats")
		}
	}
}

func TestDecoderLongCodes(t *testing.T) {
	// Lengths 1..15 then one more 15: a complete code with every length.
	lengths := make([]uint8, 16)
	for i := 0; i < 15; i++ {
		lengths[i] = uint8(i + 1)
	}
	lengths[15] = 15
	d, err := NewDecoder(lengths)
	if err != nil {
		t.Fatal(err)
	}
	syms := []int{15, 14, 0, 9, 10, 13, 1, 15}
	r := bitio.NewReader(bytes.NewReader(encodeSymbols(t, lengths, syms)))
	for _, want := range syms {
		if got, err := d.Decode(r); err != nil || got != want {
			t.Fatalf("got %d,%v want %d", got, err, want)
		}
	}
}

func TestDecoderValidation(t *testing.T) {
	if _, err := NewDecoder([]uint8{1, 1, 1}); !errors.Is(err, ErrOversubscribed) {
		t.Fatalf("want oversubscribed, got %v", err)
	}
	if _, err := NewDecoder([]uint8{1, 2}); !errors.Is(err, ErrIncomplete) {
		t.Fatalf("want incomplete, got %v", err)
	}
	if _, err := NewDecoder([]uint8{16}); err == nil {
		t.Fatal("want error for length 16")
	}
	// Empty code: builds, but every lookup is invalid.
	d, err := NewDecoder([]uint8{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Decode(bitio.NewReader(bytes.NewReader([]byte{0xff}))); !errors.Is(err, ErrInvalidCode) {
		t.Fatalf("empty code: %v", err)
	}
	// A single code of length 1 is code "0"; "1" is invalid.
	d, err = NewDecoder([]uint8{0, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	r := bitio.NewReader(bytes.NewReader([]byte{0b10}))
	if s, err := d.Decode(r); s != 2 || err != nil {
		t.Fatalf("got %d %v", s, err)
	}
	if _, err := d.Decode(r); !errors.Is(err, ErrInvalidCode) {
		t.Fatalf("want invalid code, got %v", err)
	}
}

func TestDecoderTruncated(t *testing.T) {
	lengths := []uint8{1, 2, 3, 3}
	d, _ := NewDecoder(lengths)
	// Symbol 3 is "111": give only two bits of it.
	r := bitio.NewReader(bytes.NewReader(nil))
	if _, err := d.Decode(r); err != io.ErrUnexpectedEOF {
		t.Fatalf("empty input: %v", err)
	}
	data := encodeSymbols(t, lengths, []int{0, 0, 0, 0, 0, 0})
	r = bitio.NewReader(bytes.NewReader(data))
	for i := 0; i < 8; i++ {
		if _, err := d.Decode(r); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := d.Decode(r); err != io.ErrUnexpectedEOF {
		t.Fatalf("want EOF, got %v", err)
	}
	// Long code cut off at the end of input.
	long := make([]uint8, 16)
	for i := 0; i < 15; i++ {
		long[i] = uint8(i + 1)
	}
	long[15] = 15
	d2, _ := NewDecoder(long)
	r = bitio.NewReader(bytes.NewReader([]byte{0xff}))
	if _, err := d2.Decode(r); err != io.ErrUnexpectedEOF {
		t.Fatalf("want EOF for cut long code, got %v", err)
	}
}

type brokenReader struct{}

func (brokenReader) Read([]byte) (int, error) { return 0, errors.New("broken") }

func TestDecoderReaderError(t *testing.T) {
	d, _ := NewDecoder([]uint8{1, 1})
	if _, err := d.Decode(bitio.NewReader(brokenReader{})); err == nil || err == io.ErrUnexpectedEOF {
		t.Fatalf("want underlying error, got %v", err)
	}
}

func BenchmarkLengths(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	freqs := make([]int, 286)
	for i := range freqs {
		freqs[i] = rng.Intn(10000)
	}
	for i := 0; i < b.N; i++ {
		Lengths(freqs, 15)
	}
}
