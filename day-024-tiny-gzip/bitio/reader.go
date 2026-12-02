package bitio

import (
	"bufio"
	"io"
)

// Reader reads LSB-first bit fields. It pulls one byte at a time from an
// io.ByteReader and never reads further ahead than the bits it is asked to
// look at, so after a DEFLATE stream ends the bytes that follow (a gzip
// trailer, the next member) can be read from the same Reader.
type Reader struct {
	r    io.ByteReader
	acc  uint64 // buffered bits, next bit lowest
	nacc uint   // valid bits in acc
	read int64  // bits consumed
	eof  bool
	err  error // non-EOF read error
}

// NewReader returns a Reader over r. If r is not an io.ByteReader it is
// wrapped in a bufio.Reader.
func NewReader(r io.Reader) *Reader {
	br, ok := r.(io.ByteReader)
	if !ok {
		br = bufio.NewReaderSize(r, 1<<16)
	}
	return &Reader{r: br}
}

// fill tries to make at least n bits available (n <= 56).
func (r *Reader) fill(n uint) {
	for r.nacc < n && !r.eof {
		b, err := r.r.ReadByte()
		if err != nil {
			r.eof = true
			if err != io.EOF {
				r.err = err
			}
			return
		}
		r.acc |= uint64(b) << r.nacc
		r.nacc += 8
	}
}

// Peek returns up to n bits (n <= 32) without consuming them, plus how many
// bits were really available. Near the end of the input fewer than n bits may
// be available; the missing high bits read as zero.
func (r *Reader) Peek(n uint) (uint32, uint) {
	if r.nacc < n {
		r.fill(n)
	}
	avail := r.nacc
	if avail > n {
		avail = n
	}
	return uint32(r.acc & (1<<n - 1)), avail
}

// Consume drops n bits that were returned by Peek. n must not exceed the
// number of available bits.
func (r *Reader) Consume(n uint) {
	r.acc >>= n
	r.nacc -= n
	r.read += int64(n)
}

// ReadBits reads n bits (n <= 32). It returns io.ErrUnexpectedEOF if the
// input ends first.
func (r *Reader) ReadBits(n uint) (uint32, error) {
	v, avail := r.Peek(n)
	if avail < n {
		return 0, r.eofErr()
	}
	r.Consume(n)
	return v, nil
}

func (r *Reader) eofErr() error {
	if r.err != nil {
		return r.err
	}
	return io.ErrUnexpectedEOF
}

// Err returns a non-EOF error from the underlying reader, if any.
func (r *Reader) Err() error { return r.err }

// AlignToByte drops the remaining bits of the current byte.
func (r *Reader) AlignToByte() {
	if drop := r.nacc % 8; drop != 0 {
		r.Consume(drop)
	}
}

// Aligned reports whether the reader sits on a byte boundary.
func (r *Reader) Aligned() bool { return r.nacc%8 == 0 }

// BitsRead returns the number of bits consumed so far.
func (r *Reader) BitsRead() int64 { return r.read }

// ReadByte reads one whole byte. The reader must be byte aligned. It returns
// io.EOF at a clean end of input.
func (r *Reader) ReadByte() (byte, error) {
	if !r.Aligned() {
		return 0, ErrNotAligned
	}
	if r.nacc >= 8 {
		b := byte(r.acc)
		r.Consume(8)
		return b, nil
	}
	if r.eof {
		if r.err != nil {
			return 0, r.err
		}
		return 0, io.EOF
	}
	b, err := r.r.ReadByte()
	if err != nil {
		r.eof = true
		if err != io.EOF {
			r.err = err
		}
		return 0, err
	}
	r.read += 8
	return b, nil
}

// Read implements io.Reader for byte-aligned reads.
func (r *Reader) Read(p []byte) (int, error) {
	for i := range p {
		b, err := r.ReadByte()
		if err != nil {
			if i > 0 && err == io.EOF {
				return i, nil
			}
			return i, err
		}
		p[i] = b
	}
	return len(p), nil
}
