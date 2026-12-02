// Package bitio reads and writes LSB-first bit streams, the bit order DEFLATE
// (RFC 1951) uses: the first bit of a value goes into the lowest free bit of
// the current byte.
package bitio

import (
	"errors"
	"io"
)

// ErrNotAligned is returned when byte-level I/O is attempted in the middle of
// a byte.
var ErrNotAligned = errors.New("bitio: stream is not byte aligned")

const writeBufSize = 1 << 14

// Writer packs bit fields LSB-first and writes whole bytes to an io.Writer.
// Bits are kept in a 64-bit accumulator and flushed to an internal buffer
// whenever 32 or more are pending.
type Writer struct {
	w       io.Writer
	acc     uint64 // pending bits, lowest bit first
	nacc    uint   // number of pending bits in acc
	buf     []byte
	written int64 // bits accepted so far
	err     error
}

// NewWriter returns a Writer that writes to w.
func NewWriter(w io.Writer) *Writer {
	return &Writer{w: w, buf: make([]byte, 0, writeBufSize)}
}

// WriteBits writes the low n bits of v, lowest bit first. n must be at most
// 32.
func (w *Writer) WriteBits(v uint32, n uint) {
	w.acc |= uint64(v&(1<<n-1)) << w.nacc
	w.nacc += n
	w.written += int64(n)
	if w.nacc >= 32 {
		w.buf = append(w.buf, byte(w.acc), byte(w.acc>>8), byte(w.acc>>16), byte(w.acc>>24))
		w.acc >>= 32
		w.nacc -= 32
		if len(w.buf) >= writeBufSize-8 {
			w.flushBuf()
		}
	}
}

// AlignToByte pads with zero bits up to the next byte boundary.
func (w *Writer) AlignToByte() {
	if pad := (8 - w.nacc%8) % 8; pad != 0 {
		w.WriteBits(0, pad)
	}
}

// Aligned reports whether the next bit starts a new byte.
func (w *Writer) Aligned() bool { return w.nacc%8 == 0 }

// BitsWritten returns the number of bits written so far, padding included.
func (w *Writer) BitsWritten() int64 { return w.written }

// WriteBytes writes p as whole bytes. The stream must be byte aligned.
func (w *Writer) WriteBytes(p []byte) error {
	if !w.Aligned() {
		return ErrNotAligned
	}
	w.drainAcc()
	w.written += int64(len(p)) * 8
	if len(w.buf)+len(p) <= cap(w.buf) {
		w.buf = append(w.buf, p...)
		return w.err
	}
	w.flushBuf()
	if w.err == nil {
		_, w.err = w.w.Write(p)
	}
	return w.err
}

// drainAcc moves every whole byte from the accumulator to the buffer.
func (w *Writer) drainAcc() {
	for w.nacc >= 8 {
		w.buf = append(w.buf, byte(w.acc))
		w.acc >>= 8
		w.nacc -= 8
	}
}

func (w *Writer) flushBuf() {
	if w.err == nil && len(w.buf) > 0 {
		_, w.err = w.w.Write(w.buf)
	}
	w.buf = w.buf[:0]
}

// Flush writes every complete byte to the underlying writer. Bits of a
// partial byte stay pending; call AlignToByte first to flush everything.
func (w *Writer) Flush() error {
	w.drainAcc()
	w.flushBuf()
	return w.err
}

// Err returns the first error from the underlying writer.
func (w *Writer) Err() error { return w.err }
