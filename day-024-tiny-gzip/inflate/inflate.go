// Package inflate decodes DEFLATE streams (RFC 1951): stored, fixed-Huffman
// and dynamic-Huffman blocks. Output is pushed to an io.Writer through a
// bounded buffer that keeps the last 32 KiB as the match window, so memory
// use does not grow with the size of the input.
package inflate

import (
	"errors"
	"fmt"
	"io"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/huffman"
)

// CorruptError reports invalid DEFLATE data at a bit offset.
type CorruptError struct {
	Bit int64
	Msg string
}

func (e *CorruptError) Error() string {
	return fmt.Sprintf("inflate: corrupt input at bit %d: %s", e.Bit, e.Msg)
}

// ErrTruncated wraps io.ErrUnexpectedEOF for input that ends mid-stream.
var ErrTruncated = fmt.Errorf("inflate: truncated input: %w", io.ErrUnexpectedEOF)

// BlockInfo describes one decoded block, for tools like `tgz inspect`.
type BlockInfo struct {
	Index      int
	Type       int
	Final      bool
	StartBit   int64 // offset of the block's first header bit
	HeaderBits int64 // bits before the first symbol (or stored data)
	TotalBits  int64 // whole block, header and end-of-block code included

	StoredLen int // stored blocks only

	// Dynamic blocks only.
	HLIT, HDIST, HCLEN int
	CodeLenLengths     []uint8 // lengths of the 19 code-length symbols
	LitLengths         []uint8 // HLIT literal/length code lengths
	DistLengths        []uint8 // HDIST distance code lengths

	Literals   int   // literal bytes coded with Huffman codes
	Matches    int   // length/distance pairs
	MatchBytes int64 // bytes produced by matches
	OutBytes   int64 // bytes this block produced
}

const (
	histSize = MaxDistance
	bufSize  = 1 << 17
)

var (
	fixedLit, fixedDist *huffman.Decoder
)

func init() {
	var err error
	if fixedLit, err = huffman.NewDecoder(FixedLitLengths()); err != nil {
		panic(err)
	}
	if fixedDist, err = huffman.NewDecoder(FixedDistLengths()); err != nil {
		panic(err)
	}
}

type decoder struct {
	br      *bitio.Reader
	w       io.Writer
	buf     []byte
	pos     int // write position in buf
	flushed int // buf[:flushed] already written to w
	total   int64
	onBlock func(BlockInfo)
	info    BlockInfo
}

// Inflate decodes one DEFLATE stream from br and writes the output to w. It
// stops after the final block and leaves br positioned right after it (not
// byte aligned). onBlock, if not nil, is called after each block. It returns
// the number of bytes written.
func Inflate(br *bitio.Reader, w io.Writer, onBlock func(BlockInfo)) (int64, error) {
	d := &decoder{br: br, w: w, buf: make([]byte, bufSize), onBlock: onBlock}
	err := d.run()
	if ferr := d.flush(true); err == nil {
		err = ferr
	}
	return d.total, err
}

// NewReader returns an io.ReadCloser that inflates the DEFLATE stream read
// from r. Decoding runs in a goroutine; Close stops it.
func NewReader(r io.Reader) io.ReadCloser {
	pr, pw := io.Pipe()
	go func() {
		_, err := Inflate(bitio.NewReader(r), pw, nil)
		pw.CloseWithError(err)
	}()
	return pr
}

func (d *decoder) corrupt(format string, args ...any) error {
	return &CorruptError{Bit: d.br.BitsRead(), Msg: fmt.Sprintf(format, args...)}
}

func (d *decoder) wrap(err error) error {
	switch {
	case errors.Is(err, io.ErrUnexpectedEOF):
		return ErrTruncated
	case errors.Is(err, huffman.ErrInvalidCode):
		return d.corrupt("invalid Huffman code")
	}
	return err
}

func (d *decoder) bits(n uint) (int, error) {
	v, err := d.br.ReadBits(n)
	if err != nil {
		return 0, d.wrap(err)
	}
	return int(v), nil
}

// flush writes pending output. Unless final, it also slides the buffer so
// only the last histSize bytes stay as the match window.
func (d *decoder) flush(final bool) error {
	if d.pos > d.flushed {
		if _, err := d.w.Write(d.buf[d.flushed:d.pos]); err != nil {
			return err
		}
	}
	d.flushed = d.pos
	if !final && d.pos > histSize {
		copy(d.buf, d.buf[d.pos-histSize:d.pos])
		d.pos = histSize
		d.flushed = histSize
	}
	return nil
}

func (d *decoder) run() error {
	for index := 0; ; index++ {
		start := d.br.BitsRead()
		hdr, err := d.bits(3)
		if err != nil {
			return err
		}
		d.info = BlockInfo{Index: index, Type: hdr >> 1, Final: hdr&1 == 1, StartBit: start}
		before := d.total
		switch d.info.Type {
		case Stored:
			err = d.stored()
		case Fixed:
			d.info.HeaderBits = 3
			err = d.huffmanBlock(fixedLit, fixedDist)
		case Dynamic:
			err = d.dynamic()
		default:
			return d.corrupt("reserved block type 3")
		}
		if err != nil {
			return err
		}
		d.info.OutBytes = d.total - before
		d.info.TotalBits = d.br.BitsRead() - start
		if d.onBlock != nil {
			d.onBlock(d.info)
		}
		if d.info.Final {
			return nil
		}
	}
}

func (d *decoder) stored() error {
	d.br.AlignToByte()
	var hdr [4]byte
	for i := range hdr {
		b, err := d.br.ReadByte()
		if err != nil {
			return ErrTruncated
		}
		hdr[i] = b
	}
	n := int(hdr[0]) | int(hdr[1])<<8
	nn := int(hdr[2]) | int(hdr[3])<<8
	if n != ^nn&0xffff {
		return d.corrupt("stored block length %d does not match its complement", n)
	}
	d.info.StoredLen = n
	d.info.HeaderBits = d.br.BitsRead() - d.info.StartBit
	for n > 0 {
		if d.pos == len(d.buf) {
			if err := d.flush(false); err != nil {
				return err
			}
		}
		chunk := min(n, len(d.buf)-d.pos)
		got, err := io.ReadFull(d.br, d.buf[d.pos:d.pos+chunk])
		d.pos += got
		d.total += int64(got)
		if err != nil {
			return ErrTruncated
		}
		n -= got
	}
	return nil
}

func (d *decoder) dynamic() error {
	hlit, err := d.bits(5)
	if err != nil {
		return err
	}
	hdist, err := d.bits(5)
	if err != nil {
		return err
	}
	hclen, err := d.bits(4)
	if err != nil {
		return err
	}
	hlit, hdist, hclen = hlit+257, hdist+1, hclen+4
	if hlit > 286 {
		return d.corrupt("HLIT %d is more than 286 literal/length codes", hlit)
	}
	if hdist > 30 {
		return d.corrupt("HDIST %d is more than 30 distance codes", hdist)
	}
	var clLens [19]uint8
	for i := 0; i < hclen; i++ {
		v, err := d.bits(3)
		if err != nil {
			return err
		}
		clLens[CodeLengthOrder[i]] = uint8(v)
	}
	clDec, err := huffman.NewDecoder(clLens[:])
	if err != nil {
		return d.corrupt("code-length code: %v", err)
	}
	lens := make([]uint8, hlit+hdist)
	for i := 0; i < len(lens); {
		sym, err := clDec.Decode(d.br)
		if err != nil {
			return d.wrap(err)
		}
		var rep int
		var val uint8
		switch {
		case sym < 16:
			lens[i] = uint8(sym)
			i++
			continue
		case sym == 16:
			if i == 0 {
				return d.corrupt("repeat code 16 with no previous length")
			}
			val = lens[i-1]
			if rep, err = d.bits(2); err != nil {
				return err
			}
			rep += 3
		case sym == 17:
			if rep, err = d.bits(3); err != nil {
				return err
			}
			rep += 3
		default: // 18
			if rep, err = d.bits(7); err != nil {
				return err
			}
			rep += 11
		}
		if i+rep > len(lens) {
			return d.corrupt("code length repeat runs past the end of the lengths")
		}
		for ; rep > 0; rep-- {
			lens[i] = val
			i++
		}
	}
	litLens, distLens := lens[:hlit], lens[hlit:]
	if litLens[EndOfBlock] == 0 {
		return d.corrupt("dynamic block has no end-of-block code")
	}
	lit, err := huffman.NewDecoder(litLens)
	if err != nil {
		return d.corrupt("literal/length code: %v", err)
	}
	dist, err := huffman.NewDecoder(distLens)
	if err != nil {
		return d.corrupt("distance code: %v", err)
	}
	d.info.HLIT, d.info.HDIST, d.info.HCLEN = hlit, hdist, hclen
	if d.onBlock != nil {
		d.info.CodeLenLengths = append([]uint8(nil), clLens[:]...)
		d.info.LitLengths = append([]uint8(nil), litLens...)
		d.info.DistLengths = append([]uint8(nil), distLens...)
	}
	d.info.HeaderBits = d.br.BitsRead() - d.info.StartBit
	return d.huffmanBlock(lit, dist)
}

func (d *decoder) huffmanBlock(lit, dist *huffman.Decoder) error {
	for {
		sym, err := lit.Decode(d.br)
		if err != nil {
			return d.wrap(err)
		}
		if d.pos >= len(d.buf)-258 {
			if err := d.flush(false); err != nil {
				return err
			}
		}
		if sym < 256 {
			d.buf[d.pos] = byte(sym)
			d.pos++
			d.total++
			d.info.Literals++
			continue
		}
		if sym == EndOfBlock {
			return nil
		}
		sym -= 257
		if sym >= len(LengthBase) {
			return d.corrupt("invalid literal/length symbol %d", sym+257)
		}
		length := int(LengthBase[sym])
		if e := LengthExtra[sym]; e > 0 {
			x, err := d.bits(uint(e))
			if err != nil {
				return err
			}
			length += x
		}
		dsym, err := dist.Decode(d.br)
		if err != nil {
			return d.wrap(err)
		}
		if dsym >= len(DistBase) {
			return d.corrupt("invalid distance symbol %d", dsym)
		}
		distance := int(DistBase[dsym])
		if e := DistExtra[dsym]; e > 0 {
			x, err := d.bits(uint(e))
			if err != nil {
				return err
			}
			distance += x
		}
		if int64(distance) > d.total {
			return d.corrupt("distance %d is further back than the %d bytes written", distance, d.total)
		}
		src := d.pos - distance
		if distance >= length {
			copy(d.buf[d.pos:d.pos+length], d.buf[src:src+length])
		} else {
			for i := 0; i < length; i++ {
				d.buf[d.pos+i] = d.buf[src+i]
			}
		}
		d.pos += length
		d.total += int64(length)
		d.info.Matches++
		d.info.MatchBytes += int64(length)
	}
}
