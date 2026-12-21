// Package bitio reads and writes bzip2's bit stream: big-endian, most
// significant bit first, with no byte alignment anywhere except the end of a
// stream.
package bitio

import (
	"errors"
	"io"
)

// Writer accumulates bits in memory. Blocks are built in separate Writers and
// joined with AppendBits, which is what parallel compression relies on.
type Writer struct {
	buf  []byte
	acc  uint64 // pending bits, left-aligned at bit 63 down
	nacc uint   // number of pending bits (< 8 after each call)
}

// WriteBits writes the low n bits of v (n <= 32), high bit first.
func (w *Writer) WriteBits(n uint, v uint32) {
	if n == 0 {
		return
	}
	w.acc |= uint64(v&(1<<n-1)) << (64 - w.nacc - n)
	w.nacc += n
	for w.nacc >= 8 {
		w.buf = append(w.buf, byte(w.acc>>56))
		w.acc <<= 8
		w.nacc -= 8
	}
}

// WriteBit writes a single bit.
func (w *Writer) WriteBit(b bool) {
	if b {
		w.WriteBits(1, 1)
	} else {
		w.WriteBits(1, 0)
	}
}

// WriteByte writes 8 bits.
func (w *Writer) WriteByte(b byte) error { w.WriteBits(8, uint32(b)); return nil }

// WriteUint32 writes 32 bits big-endian.
func (w *Writer) WriteUint32(v uint32) { w.WriteBits(32, v) }

// Len is the number of bits written so far.
func (w *Writer) Len() int { return len(w.buf)*8 + int(w.nacc) }

// AppendBits copies all bits of other onto the end of w.
func (w *Writer) AppendBits(other *Writer) {
	if w.nacc == 0 {
		w.buf = append(w.buf, other.buf...)
	} else {
		for _, b := range other.buf {
			w.WriteBits(8, uint32(b))
		}
	}
	if other.nacc > 0 {
		w.WriteBits(other.nacc, uint32(other.acc>>(64-other.nacc)))
	}
}

// Bytes pads the last byte with zero bits and returns everything written.
// The Writer stays usable; the padding is not counted as written.
func (w *Writer) Bytes() []byte {
	out := append([]byte(nil), w.buf...)
	if w.nacc > 0 {
		out = append(out, byte(w.acc>>56))
	}
	return out
}

// Flush pads to a byte boundary in place (end of a stream).
func (w *Writer) Flush() {
	if w.nacc > 0 {
		w.buf = append(w.buf, byte(w.acc>>56))
		w.acc, w.nacc = 0, 0
	}
}

// Reset empties the writer.
func (w *Writer) Reset() { w.buf, w.acc, w.nacc = w.buf[:0], 0, 0 }

// ErrUnexpectedEOF is returned when the stream ends in the middle of a field.
var ErrUnexpectedEOF = errors.New("bzip2: unexpected end of data")

// Reader reads bits from a byte slice. It keeps an absolute bit position so
// callers (the recover scanner, the explain command) can report offsets.
type Reader struct {
	data []byte
	pos  int // bit position
}

// NewReader reads from data starting at bit 0.
func NewReader(data []byte) *Reader { return &Reader{data: data} }

// NewReaderAt reads from data starting at the given bit.
func NewReaderAt(data []byte, bit int) *Reader { return &Reader{data: data, pos: bit} }

// Pos is the current bit position.
func (r *Reader) Pos() int { return r.pos }

// BitsLeft is how many bits remain.
func (r *Reader) BitsLeft() int { return len(r.data)*8 - r.pos }

// ReadBits reads n bits (n <= 32) as a big-endian number.
func (r *Reader) ReadBits(n uint) (uint32, error) {
	if int(n) > r.BitsLeft() {
		r.pos = len(r.data) * 8
		return 0, ErrUnexpectedEOF
	}
	var v uint32
	// Fast path: gather whole bytes when aligned enough.
	for n > 0 {
		byteIdx := r.pos >> 3
		off := uint(r.pos & 7)
		avail := 8 - off
		take := avail
		if take > n {
			take = n
		}
		b := uint32(r.data[byteIdx]) >> (avail - take) & (1<<take - 1)
		v = v<<take | b
		r.pos += int(take)
		n -= take
	}
	return v, nil
}

// ReadBit reads one bit.
func (r *Reader) ReadBit() (bool, error) {
	if r.pos >= len(r.data)*8 {
		return false, ErrUnexpectedEOF
	}
	b := r.data[r.pos>>3]>>(7-uint(r.pos&7))&1 == 1
	r.pos++
	return b, nil
}

// AlignToByte skips to the next byte boundary.
func (r *Reader) AlignToByte() { r.pos = (r.pos + 7) &^ 7 }

// Peek32 returns the next 32 bits without consuming them, padding with zeros
// past the end, and the number of real bits available (up to 32). The Huffman
// decoder uses it to look up a code in one step.
func (r *Reader) Peek32() (uint32, int) {
	left := r.BitsLeft()
	idx := r.pos >> 3
	var v uint64
	for i := 0; i < 5; i++ {
		v <<= 8
		if idx+i < len(r.data) {
			v |= uint64(r.data[idx+i])
		}
	}
	v <<= uint(r.pos & 7)
	if left > 32 {
		left = 32
	}
	return uint32(v >> 8), left
}

// Skip advances n bits.
func (r *Reader) Skip(n int) { r.pos += n }

var _ io.ByteWriter = (*Writer)(nil)
