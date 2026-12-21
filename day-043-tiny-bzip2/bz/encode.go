package bz

import (
	"tinybzip2/internal/bitio"
	"tinybzip2/internal/bwt"
	"tinybzip2/internal/crc"
	"tinybzip2/internal/huffman"
)

// Encoder compresses whole inputs held in memory.
type Encoder struct {
	// Level is the block size in units of 100,000 bytes, 1 to 9 (default 9).
	Level int
	// Workers compresses blocks in parallel when above 1. The output does not
	// change: blocks are independent once split, and are joined at their bit
	// offsets in order.
	Workers int
	// Randomise writes randomised blocks the way bzip2 0.9.0 could, flipping
	// the low bit of bytes picked by the rNums table before sorting. Modern
	// bzip2 never does this but every decoder must undo it.
	Randomise bool
	// Iterations of table refinement (bzip2 uses 4). Changing it gives valid
	// files that are no longer byte-identical to bzip2.
	Iterations int
	// Info, when set, receives a description of every block.
	Info func(BlockInfo)
}

// Compress compresses data at level 9.
func Compress(data []byte) []byte {
	var e Encoder
	return e.Compress(data)
}

func (e *Encoder) level() int {
	if e.Level < 1 || e.Level > 9 {
		return 9
	}
	return e.Level
}

// Compress writes one bzip2 stream.
func (e *Encoder) Compress(data []byte) []byte {
	level := e.level()
	blocks := splitBlocks(data, level)
	coded := make([]*bitio.Writer, len(blocks))
	infos := make([]BlockInfo, len(blocks))
	work := func(i int) {
		coded[i], infos[i] = e.compressBlock(blocks[i])
		infos[i].Index = i
	}
	if e.Workers > 1 && len(blocks) > 1 {
		runParallel(len(blocks), e.Workers, work)
	} else {
		for i := range blocks {
			work(i)
		}
	}
	var w bitio.Writer
	w.WriteBits(24, 'B'<<16|'Z'<<8|'h')
	w.WriteBits(8, uint32('0'+level))
	var combined uint32
	for i, b := range coded {
		infos[i].BitOffset = w.Len()
		w.AppendBits(b)
		combined = crc.Combine(combined, blocks[i].crc)
		if e.Info != nil {
			e.Info(infos[i])
		}
	}
	w.WriteBits(24, eosMagic>>24)
	w.WriteBits(24, eosMagic&0xFFFFFF)
	w.WriteUint32(combined)
	w.Flush()
	return w.Bytes()
}

// randomise flips the low bit of the bytes a randomised block flips, which is
// its own inverse.
func randomise(b []byte) {
	rNToGo, rTPos := int32(0), 0
	for i := range b {
		if rNToGo == 0 {
			rNToGo = rNums[rTPos]
			rTPos++
			if rTPos == 512 {
				rTPos = 0
			}
		}
		rNToGo--
		if rNToGo == 1 {
			b[i] ^= 1
		}
	}
}

// compressBlock writes one block, from its magic to its last data bit
// (BZ2_compressBlock and sendMTFValues).
func (e *Encoder) compressBlock(raw rawBlock) (*bitio.Writer, BlockInfo) {
	w := &bitio.Writer{}
	info := BlockInfo{CRC: raw.crc, BWTLen: len(raw.data), OutLen: raw.inLen, Randomised: e.Randomise}
	block := raw.data
	inUse := raw.inUse
	if e.Randomise {
		block = append([]byte(nil), block...)
		randomise(block)
		for _, b := range block {
			inUse[b] = true
		}
	}
	last, origPtr := bwt.Transform(block)
	info.OrigPtr = origPtr

	w.WriteBits(24, blockMagic>>24)
	w.WriteBits(24, blockMagic&0xFFFFFF)
	w.WriteUint32(raw.crc)
	w.WriteBit(e.Randomise)
	w.WriteBits(24, uint32(origPtr))
	info.HeaderBits = w.Len()

	m := mtfEncode(last, &inUse)
	info.InUse = m.nInUse
	info.MTFSymbols = len(m.syms)
	for _, s := range m.syms {
		if s <= runB {
			info.RunSymbols++
		}
	}
	e.sendMTFValues(w, m, &inUse, &info)
	info.Bits = w.Len()
	return w, info
}

const (
	lesserICost  = 0
	greaterICost = 15
)

func (e *Encoder) sendMTFValues(w *bitio.Writer, m mtfResult, inUse *[256]bool, info *BlockInfo) {
	alphaSize := m.alphaSize
	nMTF := len(m.syms)
	var lens [maxGroups][]uint8
	for t := range lens {
		lens[t] = make([]uint8, alphaSize)
		for v := range lens[t] {
			lens[t][v] = greaterICost
		}
	}
	var nGroups int
	switch {
	case nMTF < 200:
		nGroups = 2
	case nMTF < 600:
		nGroups = 3
	case nMTF < 1200:
		nGroups = 4
	case nMTF < 2400:
		nGroups = 5
	default:
		nGroups = 6
	}

	// Initial tables: split the alphabet into nGroups ranges of roughly equal
	// total frequency; each table is cheap inside its range.
	{
		nPart := nGroups
		remF := nMTF
		gs := 0
		for nPart > 0 {
			tFreq := remF / nPart
			ge := gs - 1
			aFreq := 0
			for aFreq < tFreq && ge < alphaSize-1 {
				ge++
				aFreq += int(m.freq[ge])
			}
			if ge > gs && nPart != nGroups && nPart != 1 && (nGroups-nPart)%2 == 1 {
				aFreq -= int(m.freq[ge])
				ge--
			}
			for v := 0; v < alphaSize; v++ {
				if v >= gs && v <= ge {
					lens[nPart-1][v] = lesserICost
				} else {
					lens[nPart-1][v] = greaterICost
				}
			}
			nPart--
			gs = ge + 1
			remF -= aFreq
		}
	}

	// Refine: give each group of 50 symbols the cheapest table, then rebuild
	// each table's Huffman code from the symbols it was given.
	iters := e.Iterations
	if iters <= 0 {
		iters = 4
	}
	selectors := make([]byte, 0, nMTF/groupSize+1)
	rfreq := make([][]int32, nGroups)
	for t := range rfreq {
		rfreq[t] = make([]int32, alphaSize)
	}
	for iter := 0; iter < iters; iter++ {
		for t := 0; t < nGroups; t++ {
			for v := range rfreq[t] {
				rfreq[t][v] = 0
			}
		}
		selectors = selectors[:0]
		for gs := 0; gs < nMTF; gs += groupSize {
			ge := min(gs+groupSize, nMTF)
			var cost [maxGroups]int
			for _, s := range m.syms[gs:ge] {
				for t := 0; t < nGroups; t++ {
					cost[t] += int(lens[t][s])
				}
			}
			bc, bt := 999999999, -1
			for t := 0; t < nGroups; t++ {
				if cost[t] < bc {
					bc, bt = cost[t], t
				}
			}
			selectors = append(selectors, byte(bt))
			for _, s := range m.syms[gs:ge] {
				rfreq[bt][s]++
			}
		}
		for t := 0; t < nGroups; t++ {
			huffman.MakeCodeLengths(lens[t], rfreq[t], encMaxLen)
		}
	}

	codes := make([][]uint32, nGroups)
	for t := 0; t < nGroups; t++ {
		codes[t] = make([]uint32, alphaSize)
		huffman.AssignCodes(codes[t], lens[t])
	}

	// Symbol map.
	mark := w.Len()
	var inUse16 [16]bool
	for i := 0; i < 16; i++ {
		for j := 0; j < 16; j++ {
			if inUse[i*16+j] {
				inUse16[i] = true
			}
		}
	}
	for i := 0; i < 16; i++ {
		w.WriteBit(inUse16[i])
	}
	for i := 0; i < 16; i++ {
		if inUse16[i] {
			for j := 0; j < 16; j++ {
				w.WriteBit(inUse[i*16+j])
			}
		}
	}
	info.MapBits = w.Len() - mark

	// Selectors, move-to-front coded, in unary.
	mark = w.Len()
	w.WriteBits(3, uint32(nGroups))
	w.WriteBits(15, uint32(len(selectors)))
	pos := [maxGroups]byte{0, 1, 2, 3, 4, 5}
	for _, sel := range selectors {
		j := 0
		for pos[j] != sel {
			j++
		}
		copy(pos[1:j+1], pos[:j])
		pos[0] = sel
		for k := 0; k < j; k++ {
			w.WriteBit(true)
		}
		w.WriteBit(false)
	}
	info.Groups, info.Selectors = nGroups, len(selectors)
	info.SelectorBits = w.Len() - mark

	// Code lengths as deltas.
	mark = w.Len()
	for t := 0; t < nGroups; t++ {
		curr := lens[t][0]
		w.WriteBits(5, uint32(curr))
		for i := 0; i < alphaSize; i++ {
			for curr < lens[t][i] {
				w.WriteBits(2, 2)
				curr++
			}
			for curr > lens[t][i] {
				w.WriteBits(2, 3)
				curr--
			}
			w.WriteBit(false)
		}
	}
	info.TableBits = w.Len() - mark

	// The data.
	mark = w.Len()
	for g, gs := 0, 0; gs < nMTF; g, gs = g+1, gs+groupSize {
		t := selectors[g]
		l, c := lens[t], codes[t]
		for _, s := range m.syms[gs:min(gs+groupSize, nMTF)] {
			w.WriteBits(uint(l[s]), c[s])
		}
	}
	info.DataBits = w.Len() - mark
}
