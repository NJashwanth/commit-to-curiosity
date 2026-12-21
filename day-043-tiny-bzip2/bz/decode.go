package bz

import (
	"tinybzip2/internal/bitio"
	"tinybzip2/internal/crc"
	"tinybzip2/internal/huffman"
)

// Decoder decompresses whole .bz2 files held in memory.
type Decoder struct {
	// Info, when set, receives a description of every block.
	Info func(BlockInfo)
	// Lenient skips CRC checks (used by the recover command to salvage data).
	Lenient bool
	// tt is reused between blocks.
	tt []uint32
}

// Decompress decodes all streams in data. Data after the last stream that
// does not start with "BZh" is ignored, as the bzip2 tool does.
func Decompress(data []byte) ([]byte, error) {
	var d Decoder
	return d.Decompress(data)
}

// Decompress decodes all streams in data.
func (d *Decoder) Decompress(data []byte) ([]byte, error) {
	var out []byte
	r := bitio.NewReader(data)
	stream := 0
	for {
		var err error
		out, err = d.readStream(r, out, stream)
		if err != nil {
			return out, err
		}
		stream++
		r.AlignToByte()
		rest := data[r.Pos()/8:]
		if len(rest) < 4 || rest[0] != 'B' || rest[1] != 'Z' || rest[2] != 'h' {
			return out, nil
		}
	}
}

func readMagic(r *bitio.Reader) (uint64, error) {
	hi, err := r.ReadBits(24)
	if err != nil {
		return 0, ErrUnexpectedEO
	}
	lo, err := r.ReadBits(24)
	if err != nil {
		return 0, ErrUnexpectedEO
	}
	return uint64(hi)<<24 | uint64(lo), nil
}

func (d *Decoder) readStream(r *bitio.Reader, out []byte, stream int) ([]byte, error) {
	hdr, err := r.ReadBits(24)
	if err != nil || hdr != 'B'<<16|'Z'<<8|'h' {
		return out, ErrHeader
	}
	lvl, err := r.ReadBits(8)
	if err != nil || lvl < '1' || lvl > '9' {
		return out, ErrHeader
	}
	maxBlock := int(lvl-'0') * 100000
	var combined uint32
	for idx := 0; ; idx++ {
		start := r.Pos()
		m, err := readMagic(r)
		if err != nil {
			return out, err
		}
		if m == eosMagic {
			stored, err := r.ReadBits(32)
			if err != nil {
				return out, ErrUnexpectedEO
			}
			if stored != combined && !d.Lenient {
				return out, ErrStreamCRC
			}
			return out, nil
		}
		if m != blockMagic {
			return out, ErrMagic
		}
		info := BlockInfo{Stream: stream, Index: idx, BitOffset: start}
		before := len(out)
		out, err = d.readBlock(r, out, maxBlock, &info)
		if err != nil {
			return out, err
		}
		got := crc.Checksum(out[before:])
		if got != info.CRC && !d.Lenient {
			return out, ErrBlockCRC
		}
		combined = crc.Combine(combined, info.CRC)
		info.Bits = r.Pos() - start
		info.OutLen = len(out) - before
		if d.Info != nil {
			d.Info(info)
		}
	}
}

// readBlock reads one block after its magic and appends its bytes to out.
func (d *Decoder) readBlock(r *bitio.Reader, out []byte, maxBlock int, info *BlockInfo) ([]byte, error) {
	start := r.Pos() - 48
	v, err := r.ReadBits(32)
	if err != nil {
		return out, ErrUnexpectedEO
	}
	info.CRC = v
	rnd, err := r.ReadBit()
	if err != nil {
		return out, ErrUnexpectedEO
	}
	info.Randomised = rnd
	v, err = r.ReadBits(24)
	if err != nil {
		return out, ErrUnexpectedEO
	}
	origPtr := int(v)
	info.OrigPtr = origPtr
	info.HeaderBits = r.Pos() - start

	// Symbol map: 16 bits saying which ranges of 16 bytes are used, then 16
	// bits for each used range.
	mark := r.Pos()
	ranges, err := r.ReadBits(16)
	if err != nil {
		return out, ErrUnexpectedEO
	}
	var seqToUnseq [256]byte
	nInUse := 0
	for i := 0; i < 16; i++ {
		if ranges&(0x8000>>uint(i)) == 0 {
			continue
		}
		bits, err := r.ReadBits(16)
		if err != nil {
			return out, ErrUnexpectedEO
		}
		for j := 0; j < 16; j++ {
			if bits&(0x8000>>uint(j)) != 0 {
				seqToUnseq[nInUse] = byte(i*16 + j)
				nInUse++
			}
		}
	}
	if nInUse == 0 {
		return out, ErrData
	}
	info.InUse = nInUse
	info.MapBits = r.Pos() - mark
	alphaSize := nInUse + 2

	// Selectors: how many tables, then one unary-coded, move-to-front-coded
	// table number per 50 symbols.
	mark = r.Pos()
	g, err := r.ReadBits(3)
	if err != nil {
		return out, ErrUnexpectedEO
	}
	nGroups := int(g)
	if nGroups < minGroups || nGroups > maxGroups {
		return out, ErrData
	}
	ns, err := r.ReadBits(15)
	if err != nil {
		return out, ErrUnexpectedEO
	}
	nSelectors := int(ns)
	if nSelectors < 1 {
		return out, ErrData
	}
	selectors := make([]byte, 0, min(nSelectors, maxSelectors))
	pos := [maxGroups]byte{0, 1, 2, 3, 4, 5}
	for i := 0; i < nSelectors; i++ {
		j := 0
		for {
			b, err := r.ReadBit()
			if err != nil {
				return out, ErrUnexpectedEO
			}
			if !b {
				break
			}
			j++
			if j >= nGroups {
				return out, ErrData
			}
		}
		// bzip2 1.0.8 reads selectors past the limit but ignores them.
		if i < maxSelectors {
			tmp := pos[j]
			copy(pos[1:j+1], pos[:j])
			pos[0] = tmp
			selectors = append(selectors, tmp)
		}
	}
	info.Groups, info.Selectors = nGroups, len(selectors)
	info.SelectorBits = r.Pos() - mark

	// Code lengths: 5 bits for the first, then +1/-1 steps per symbol.
	mark = r.Pos()
	decoders := make([]*huffman.Decoder, nGroups)
	lens := make([]uint8, alphaSize)
	for t := 0; t < nGroups; t++ {
		c, err := r.ReadBits(5)
		if err != nil {
			return out, ErrUnexpectedEO
		}
		curr := int(c)
		for i := 0; i < alphaSize; i++ {
			for {
				if curr < 1 || curr > maxCodeLen {
					return out, ErrData
				}
				b, err := r.ReadBit()
				if err != nil {
					return out, ErrUnexpectedEO
				}
				if !b {
					break
				}
				b, err = r.ReadBit()
				if err != nil {
					return out, ErrUnexpectedEO
				}
				if b {
					curr--
				} else {
					curr++
				}
			}
			lens[i] = uint8(curr)
		}
		decoders[t] = huffman.NewDecoder(lens)
	}
	info.TableBits = r.Pos() - mark

	// The symbols: MTF positions with runs of the front symbol coded in
	// bijective base 2 by RUNA (1) and RUNB (2).
	mark = r.Pos()
	if cap(d.tt) < maxBlock {
		d.tt = make([]uint32, maxBlock)
	}
	tt := d.tt[:maxBlock]
	var unzftab [256]int32
	var yy [256]byte
	for i := 0; i < 256; i++ {
		yy[i] = byte(i)
	}
	eob := nInUse + 1
	nblock := 0
	groupNo, groupPos := -1, 0
	var dec *huffman.Decoder
	nextSym := func() (int, error) {
		if groupPos == 0 {
			groupNo++
			if groupNo >= len(selectors) {
				return 0, ErrData
			}
			groupPos = groupSize
			dec = decoders[selectors[groupNo]]
		}
		groupPos--
		bits, avail := r.Peek32()
		sym, n, err := dec.Decode(bits)
		if err != nil {
			return 0, ErrData
		}
		if n > avail {
			return 0, ErrUnexpectedEO
		}
		r.Skip(n)
		if sym >= alphaSize {
			return 0, ErrData
		}
		return sym, nil
	}
	sym, err := nextSym()
	if err != nil {
		return out, err
	}
	nMTF, nRun := 1, 0
	for sym != eob {
		if sym == runA || sym == runB {
			es := 0
			n := 1
			for sym == runA || sym == runB {
				if n >= 2*1024*1024 {
					return out, ErrData
				}
				if sym == runA {
					es += n
				} else {
					es += 2 * n
				}
				n *= 2
				nRun++
				if sym, err = nextSym(); err != nil {
					return out, err
				}
				nMTF++
			}
			uc := seqToUnseq[yy[0]]
			if nblock+es > maxBlock {
				return out, ErrTooBig
			}
			unzftab[uc] += int32(es)
			for ; es > 0; es-- {
				tt[nblock] = uint32(uc)
				nblock++
			}
			continue
		}
		if nblock >= maxBlock {
			return out, ErrTooBig
		}
		nn := sym - 1
		if nn >= nInUse {
			return out, ErrData
		}
		s := yy[nn]
		copy(yy[1:nn+1], yy[:nn])
		yy[0] = s
		uc := seqToUnseq[s]
		unzftab[uc]++
		tt[nblock] = uint32(uc)
		nblock++
		if sym, err = nextSym(); err != nil {
			return out, err
		}
		nMTF++
	}
	info.DataBits = r.Pos() - mark
	info.MTFSymbols, info.RunSymbols = nMTF, nRun
	info.BWTLen = nblock
	if origPtr < 0 || origPtr >= nblock {
		return out, ErrData
	}

	// Inverse BWT: tt[i] gets, in its high 24 bits, the position of the next
	// character, so following the chain from origPtr reads the block forwards.
	var cftab [257]int32
	for i := 0; i < 256; i++ {
		cftab[i+1] = cftab[i] + unzftab[i]
	}
	for i := 0; i < nblock; i++ {
		uc := byte(tt[i])
		tt[cftab[uc]] |= uint32(i) << 8
		cftab[uc]++
	}
	return undoRLE1(out, tt[:nblock], origPtr, info.Randomised), nil
}

// undoRLE1 walks the BWT chain from origPtr, undoes randomisation if asked
// and expands bzip2's first run-length stage: four equal bytes are followed
// by a count of 0 to 251 more.
func undoRLE1(out []byte, tt []uint32, origPtr int, randomised bool) []byte {
	tPos := tt[origPtr] >> 8
	rNToGo, rTPos := int32(0), 0
	last, run := -1, 0
	for i := 0; i < len(tt); i++ {
		tPos = tt[tPos]
		b := byte(tPos)
		tPos >>= 8
		if randomised {
			if rNToGo == 0 {
				rNToGo = rNums[rTPos]
				rTPos++
				if rTPos == 512 {
					rTPos = 0
				}
			}
			rNToGo--
			if rNToGo == 1 {
				b ^= 1
			}
		}
		if run == 4 {
			for k := 0; k < int(b); k++ {
				out = append(out, byte(last))
			}
			run, last = 0, -1
			continue
		}
		if int(b) == last {
			run++
		} else {
			last, run = int(b), 1
		}
		out = append(out, b)
	}
	return out
}
