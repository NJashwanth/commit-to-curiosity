// Package deflate writes DEFLATE streams (RFC 1951).
//
// Input goes through the lz77 matcher. Every 16384 tokens (or 256 KiB of
// input) the pending tokens become one block, and the writer prices that
// block three ways (stored, fixed Huffman, dynamic Huffman) down to the exact
// bit and writes the cheapest.
package deflate

import (
	"errors"
	"io"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/huffman"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/inflate"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/lz77"
)

// Block limits. A block ends when either is reached.
const (
	BlockTokens = 1 << 14
	BlockBytes  = 1 << 18
	maxStored   = 65535
)

// ErrClosed is returned when writing to a closed Writer.
var ErrClosed = errors.New("deflate: write to closed writer")

// BlockStat records the choice made for one block.
type BlockStat struct {
	Type   int   // inflate.Stored, inflate.Fixed or inflate.Dynamic
	Bits   int64 // bits written for the block
	Cost   [3]int64
	Tokens int
	Bytes  int
}

var (
	lengthCode [256]uint8 // length-3 -> index into inflate.LengthBase
	distLow    [256]uint8 // dist-1 < 256 -> distance code
	distHigh   [256]uint8 // (dist-1)>>7 for dist-1 >= 256
	fixedLit   = huffman.NewEncoder(inflate.FixedLitLengths())
	fixedDist  = huffman.NewEncoder(inflate.FixedDistLengths())
)

func init() {
	for c, base := range inflate.LengthBase {
		for l := int(base); l < int(base)+1<<inflate.LengthExtra[c]; l++ {
			lengthCode[l-3] = uint8(c)
		}
	}
	for c, base := range inflate.DistBase {
		for d := int(base); d < int(base)+1<<inflate.DistExtra[c] && d <= inflate.MaxDistance; d++ {
			if d-1 < 256 {
				distLow[d-1] = uint8(c)
			} else {
				distHigh[(d-1)>>7] = uint8(c)
			}
		}
	}
}

func distCode(d int) int {
	if d <= 256 {
		return int(distLow[d-1])
	}
	return int(distHigh[(d-1)>>7])
}

// Writer compresses data written to it.
type Writer struct {
	bw      *bitio.Writer
	m       *lz77.Matcher
	tokens  []lz77.Token
	raw     []byte // input not yet in a written block, lookahead included
	covered int    // raw bytes covered by pending tokens
	closed  bool
	err     error

	// Blocks lists every block written so far.
	Blocks []BlockStat
	// In counts uncompressed bytes accepted.
	In int64
}

// NewWriter returns a Writer at the given level (1 fastest, 9 smallest).
func NewWriter(w io.Writer, level int) (*Writer, error) {
	m, err := lz77.NewMatcher(level)
	if err != nil {
		return nil, err
	}
	return &Writer{
		bw:     bitio.NewWriter(w),
		m:      m,
		tokens: make([]lz77.Token, 0, BlockTokens),
	}, nil
}

// Write compresses p. Output is produced a block at a time.
func (w *Writer) Write(p []byte) (int, error) {
	if w.closed {
		return 0, ErrClosed
	}
	n := len(p)
	for len(p) > 0 && w.err == nil {
		k := w.m.Fill(p)
		w.raw = append(w.raw, p[:k]...)
		p = p[k:]
		w.tokenize(false)
	}
	if w.err != nil {
		return 0, w.err
	}
	w.In += int64(n)
	return n, nil
}

// Close flushes the remaining input as the final block and pads to a byte
// boundary. It does not close the underlying writer.
func (w *Writer) Close() error {
	if w.closed {
		return w.err
	}
	w.closed = true
	w.tokenize(true)
	w.writeBlock(true)
	w.bw.AlignToByte()
	if err := w.bw.Flush(); w.err == nil {
		w.err = err
	}
	return w.err
}

// BitsWritten returns the compressed size so far in bits.
func (w *Writer) BitsWritten() int64 { return w.bw.BitsWritten() }

func (w *Writer) tokenize(final bool) {
	for w.err == nil {
		var c int
		w.tokens, c = w.m.Tokenize(w.tokens, final, BlockTokens, BlockBytes-w.covered)
		w.covered += c
		if len(w.tokens) < BlockTokens && w.covered < BlockBytes {
			return
		}
		w.writeBlock(false)
	}
}

// blockPlan holds everything needed to price and write one block.
type blockPlan struct {
	litFreq  [286]int
	distFreq [30]int
	extra    int64 // length and distance extra bits

	litLens, distLens []uint8
	hlit, hdist       int
	rle               []rleSym
	clFreq            [19]int
	clLens            []uint8
	hclen             int
}

type rleSym struct {
	sym   uint8
	extra uint8 // value of the extra bits (16: 2 bits, 17: 3 bits, 18: 7 bits)
}

var rleExtraBits = [19]uint8{16: 2, 17: 3, 18: 7}

func (w *Writer) writeBlock(final bool) {
	if w.err != nil {
		return
	}
	p := &blockPlan{}
	p.litFreq[inflate.EndOfBlock] = 1
	for _, t := range w.tokens {
		if !t.IsMatch() {
			p.litFreq[t.Lit()]++
			continue
		}
		lc := lengthCode[t.Length()-3]
		dc := distCode(t.Dist())
		p.litFreq[257+int(lc)]++
		p.distFreq[dc]++
		p.extra += int64(inflate.LengthExtra[lc]) + int64(inflate.DistExtra[dc])
	}
	p.buildDynamic()

	raw := w.raw[:w.covered]
	start := w.bw.BitsWritten()
	stat := BlockStat{Tokens: len(w.tokens), Bytes: len(raw)}
	stat.Cost[inflate.Stored] = storedCost(start, len(raw))
	stat.Cost[inflate.Fixed] = 3 + huffman.Cost(p.litFreq[:], fixedLit.Lengths) +
		huffman.Cost(p.distFreq[:], fixedDist.Lengths) + p.extra
	stat.Cost[inflate.Dynamic] = p.dynamicCost()

	stat.Type = inflate.Fixed
	if stat.Cost[inflate.Dynamic] < stat.Cost[stat.Type] {
		stat.Type = inflate.Dynamic
	}
	if stat.Cost[inflate.Stored] < stat.Cost[stat.Type] {
		stat.Type = inflate.Stored
	}
	switch stat.Type {
	case inflate.Stored:
		w.writeStored(raw, final)
	case inflate.Fixed:
		w.bw.WriteBits(boolBit(final)|inflate.Fixed<<1, 3)
		w.writeTokens(fixedLit, fixedDist)
	default:
		w.bw.WriteBits(boolBit(final)|inflate.Dynamic<<1, 3)
		w.writeDynamicHeader(p)
		w.writeTokens(huffman.NewEncoder(p.litLens), huffman.NewEncoder(p.distLens))
	}
	stat.Bits = w.bw.BitsWritten() - start
	w.Blocks = append(w.Blocks, stat)

	w.raw = w.raw[:copy(w.raw, w.raw[w.covered:])]
	w.covered = 0
	w.tokens = w.tokens[:0]
	if err := w.bw.Flush(); err != nil {
		w.err = err
	}
}

func boolBit(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// storedCost prices n raw bytes as stored blocks starting at bit offset pos.
func storedCost(pos int64, n int) int64 {
	chunks := (n + maxStored - 1) / maxStored
	if chunks == 0 {
		chunks = 1
	}
	pad := (8 - (pos+3)%8) % 8
	// First chunk: header + padding; later chunks start aligned, so their
	// 3 header bits are followed by 5 bits of padding.
	return 3 + pad + int64(chunks-1)*8 + int64(chunks)*32 + int64(n)*8
}

func (w *Writer) writeStored(raw []byte, final bool) {
	for {
		n := min(len(raw), maxStored)
		last := n == len(raw)
		w.bw.WriteBits(boolBit(final && last)|inflate.Stored<<1, 3)
		w.bw.AlignToByte()
		hdr := []byte{byte(n), byte(n >> 8), ^byte(n), ^byte(n >> 8)}
		w.bw.WriteBytes(hdr)
		if err := w.bw.WriteBytes(raw[:n]); err != nil {
			w.err = err
			return
		}
		raw = raw[n:]
		if last {
			return
		}
	}
}

func (w *Writer) writeTokens(lit, dist *huffman.Encoder) {
	bw := w.bw
	for _, t := range w.tokens {
		if !t.IsMatch() {
			b := t.Lit()
			bw.WriteBits(uint32(lit.Codes[b]), uint(lit.Lengths[b]))
			continue
		}
		length, d := t.Length(), t.Dist()
		lc := int(lengthCode[length-3])
		sym := 257 + lc
		bw.WriteBits(uint32(lit.Codes[sym]), uint(lit.Lengths[sym]))
		if e := inflate.LengthExtra[lc]; e > 0 {
			bw.WriteBits(uint32(length-int(inflate.LengthBase[lc])), uint(e))
		}
		dc := distCode(d)
		bw.WriteBits(uint32(dist.Codes[dc]), uint(dist.Lengths[dc]))
		if e := inflate.DistExtra[dc]; e > 0 {
			bw.WriteBits(uint32(d-int(inflate.DistBase[dc])), uint(e))
		}
	}
	eob := inflate.EndOfBlock
	bw.WriteBits(uint32(lit.Codes[eob]), uint(lit.Lengths[eob]))
}

// atLeastTwo returns freqs with dummy counts added so at least two symbols
// are used. A code with a single symbol would be incomplete, which some
// decoders reject.
func atLeastTwo(freqs []int) []int {
	used := 0
	for _, f := range freqs {
		if f > 0 {
			used++
		}
	}
	if used >= 2 {
		return freqs
	}
	f := append([]int(nil), freqs...)
	for i := 0; used < 2; i++ {
		if f[i] == 0 {
			f[i] = 1
			used++
		}
	}
	return f
}

// buildDynamic computes the dynamic Huffman codes and the run-length coded
// code lengths for the block's header.
func (p *blockPlan) buildDynamic() {
	p.litLens = huffman.Lengths(atLeastTwo(p.litFreq[:]), huffman.MaxBits)
	p.distLens = huffman.Lengths(atLeastTwo(p.distFreq[:]), huffman.MaxBits)
	p.hlit = 286
	for p.hlit > 257 && p.litLens[p.hlit-1] == 0 {
		p.hlit--
	}
	p.hdist = 30
	for p.hdist > 1 && p.distLens[p.hdist-1] == 0 {
		p.hdist--
	}
	all := append(append([]uint8(nil), p.litLens[:p.hlit]...), p.distLens[:p.hdist]...)
	p.rle = runLengths(all)
	for _, s := range p.rle {
		p.clFreq[s.sym]++
	}
	p.clLens = huffman.Lengths(atLeastTwo(p.clFreq[:]), 7)
	p.hclen = 19
	for p.hclen > 4 && p.clLens[inflate.CodeLengthOrder[p.hclen-1]] == 0 {
		p.hclen--
	}
}

// runLengths codes a sequence of code lengths with the code-length
// alphabet: 0-15 literally, 16 repeats the previous length 3-6 times, 17
// repeats zero 3-10 times and 18 repeats zero 11-138 times.
func runLengths(lens []uint8) []rleSym {
	var out []rleSym
	for i := 0; i < len(lens); {
		l := lens[i]
		run := 1
		for i+run < len(lens) && lens[i+run] == l {
			run++
		}
		i += run
		if l == 0 {
			for run >= 11 {
				r := min(run, 138)
				out = append(out, rleSym{18, uint8(r - 11)})
				run -= r
			}
			if run >= 3 {
				out = append(out, rleSym{17, uint8(run - 3)})
				run = 0
			}
		} else {
			out = append(out, rleSym{l, 0})
			run--
			for run >= 3 {
				r := min(run, 6)
				out = append(out, rleSym{16, uint8(r - 3)})
				run -= r
			}
		}
		for ; run > 0; run-- {
			out = append(out, rleSym{l, 0})
		}
	}
	return out
}

func (p *blockPlan) dynamicCost() int64 {
	c := int64(3 + 5 + 5 + 4 + 3*p.hclen)
	for _, s := range p.rle {
		c += int64(p.clLens[s.sym]) + int64(rleExtraBits[s.sym])
	}
	return c + huffman.Cost(p.litFreq[:], p.litLens) + huffman.Cost(p.distFreq[:], p.distLens) + p.extra
}

func (w *Writer) writeDynamicHeader(p *blockPlan) {
	bw := w.bw
	bw.WriteBits(uint32(p.hlit-257), 5)
	bw.WriteBits(uint32(p.hdist-1), 5)
	bw.WriteBits(uint32(p.hclen-4), 4)
	for _, s := range inflate.CodeLengthOrder[:p.hclen] {
		bw.WriteBits(uint32(p.clLens[s]), 3)
	}
	cl := huffman.NewEncoder(p.clLens)
	for _, s := range p.rle {
		bw.WriteBits(uint32(cl.Codes[s.sym]), uint(cl.Lengths[s.sym]))
		if e := rleExtraBits[s.sym]; e > 0 {
			bw.WriteBits(uint32(s.extra), uint(e))
		}
	}
}
