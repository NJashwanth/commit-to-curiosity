package huffman

import (
	"errors"
	"fmt"
	"io"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
)

// Errors returned while building or using a Decoder.
var (
	ErrOversubscribed = errors.New("huffman: over-subscribed code lengths")
	ErrIncomplete     = errors.New("huffman: incomplete code lengths")
	ErrInvalidCode    = errors.New("huffman: invalid code in stream")
)

// primaryBits is the width of the first-level lookup table. Codes up to this
// length decode with one lookup; longer ones follow a link into a
// second-level table indexed by their remaining bits.
const primaryBits = 9

// Table entry layout:
//
//	bits 0-4   code length (leaf) or second-level table width (link)
//	bit  5     link flag
//	bits 8-31  symbol (leaf) or second-level table offset (link)
//
// An all-zero entry marks a bit pattern that is not a valid code.
const (
	entryLenMask = 0x1f
	entryLink    = 0x20
	entryShift   = 8
)

// Decoder decodes one canonical Huffman code from an LSB-first bit stream
// with table lookups.
type Decoder struct {
	table   []uint32
	maxLen  uint8
	nsyms   int // symbols with a nonzero length
	primary uint
}

// NewDecoder builds a decoder for the code described by lengths. It rejects
// over-subscribed codes and incomplete codes, except the two incomplete
// shapes that real encoders produce and RFC 1951 decoders accept: no codes at
// all, and a single code of length 1.
func NewDecoder(lengths []uint8) (*Decoder, error) {
	var count [MaxBits + 1]int
	d := &Decoder{}
	for _, l := range lengths {
		if l > MaxBits {
			return nil, fmt.Errorf("huffman: code length %d exceeds %d", l, MaxBits)
		}
		if l > 0 {
			count[l]++
			d.nsyms++
			if l > d.maxLen {
				d.maxLen = l
			}
		}
	}
	left := 1
	for l := 1; l <= MaxBits; l++ {
		left = left<<1 - count[l]
		if left < 0 {
			return nil, ErrOversubscribed
		}
	}
	if left > 0 && !(d.nsyms == 0 || (d.nsyms == 1 && d.maxLen == 1)) {
		return nil, ErrIncomplete
	}

	d.primary = primaryBits
	if uint(d.maxLen) < d.primary {
		d.primary = uint(d.maxLen)
	}
	if d.nsyms == 0 {
		d.primary = 1
	}
	codes := Canonical(lengths)

	// Width of the second-level table hanging off each primary slot.
	sub := make(map[uint16]uint8)
	for s, l := range lengths {
		if uint(l) > d.primary {
			rev := Reverse(codes[s], l)
			p := rev & (1<<d.primary - 1)
			if w := l - uint8(d.primary); w > sub[p] {
				sub[p] = w
			}
		}
	}
	size := 1 << d.primary
	offsets := make(map[uint16]int, len(sub))
	for p := uint16(0); int(p) < 1<<d.primary; p++ {
		if w, ok := sub[p]; ok {
			offsets[p] = size
			size += 1 << w
		}
	}
	d.table = make([]uint32, size)
	for p, off := range offsets {
		d.table[p] = uint32(off)<<entryShift | entryLink | uint32(sub[p])
	}
	for s, l := range lengths {
		if l == 0 {
			continue
		}
		rev := uint32(Reverse(codes[s], l))
		entry := uint32(s)<<entryShift | uint32(l)
		if uint(l) <= d.primary {
			for i := rev; i < 1<<d.primary; i += 1 << l {
				d.table[i] = entry
			}
			continue
		}
		p := uint16(rev & (1<<d.primary - 1))
		off, w := offsets[p], sub[p]
		rest := rev >> d.primary
		for i := rest; i < 1<<w; i += 1 << (uint(l) - d.primary) {
			d.table[off+int(i)] = entry
		}
	}
	return d, nil
}

// MaxLen returns the longest code length.
func (d *Decoder) MaxLen() int { return int(d.maxLen) }

// Symbols returns how many symbols have a code.
func (d *Decoder) Symbols() int { return d.nsyms }

// Decode reads one symbol. It returns ErrInvalidCode for a bit pattern that
// is not a code and io.ErrUnexpectedEOF if the input ends inside a code.
func (d *Decoder) Decode(r *bitio.Reader) (int, error) {
	need := d.primary
	bits, avail := r.Peek(need)
	e := d.table[bits]
	if e&entryLink != 0 {
		need += uint(e & entryLenMask)
		bits, avail = r.Peek(need)
		e = d.table[e>>entryShift+bits>>d.primary]
	}
	l := uint(e & entryLenMask)
	if l == 0 && avail == need {
		return 0, ErrInvalidCode
	}
	if l == 0 || l > avail {
		// The input ended inside a code.
		if r.Err() != nil {
			return 0, r.Err()
		}
		return 0, io.ErrUnexpectedEOF
	}
	r.Consume(l)
	return int(e >> entryShift), nil
}
