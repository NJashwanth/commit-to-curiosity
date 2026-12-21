package bz

import "tinybzip2/internal/crc"

// rawBlock is one block's worth of input after the first run-length stage,
// split exactly where bzip2 1.0.8 splits it.
type rawBlock struct {
	data  []byte // after RLE1
	crc   uint32 // CRC of the original bytes this block covers
	inUse [256]bool
	inLen int // original bytes covered
}

// splitBlocks runs bzip2's first stage. Runs of 4 to 255 equal bytes become
// four bytes and a count of the rest (0 to 251). bzip2 buffers the current
// run and only adds it to the block when the run ends; it closes a block as
// soon as the block holds at least 100000*level-19 bytes, so a pending run
// moves to the next block whole, along with its bytes' share of the CRC.
func splitBlocks(data []byte, level int) []rawBlock {
	nblockMax := 100000*level - 19
	var blocks []rawBlock
	cur := rawBlock{data: make([]byte, 0, min(nblockMax+5, len(data)+5))}
	c := crc.Init
	inCh, inLen := 256, 0
	addPair := func() {
		ch := byte(inCh)
		c = crc.UpdateRun(c, ch, inLen)
		cur.inLen += inLen
		cur.inUse[ch] = true
		switch inLen {
		case 1:
			cur.data = append(cur.data, ch)
		case 2:
			cur.data = append(cur.data, ch, ch)
		case 3:
			cur.data = append(cur.data, ch, ch, ch)
		default:
			cur.inUse[inLen-4] = true
			cur.data = append(cur.data, ch, ch, ch, ch, byte(inLen-4))
		}
	}
	finish := func() {
		cur.crc = crc.Finish(c)
		blocks = append(blocks, cur)
		cur = rawBlock{data: make([]byte, 0, min(nblockMax+5, len(data)+5))}
		c = crc.Init
	}
	for _, b := range data {
		if len(cur.data) >= nblockMax {
			finish()
		}
		ch := int(b)
		// ADD_CHAR_TO_BLOCK.
		if ch != inCh && inLen == 1 {
			c = crc.UpdateByte(c, byte(inCh))
			cur.inLen++
			cur.inUse[inCh] = true
			cur.data = append(cur.data, byte(inCh))
			inCh = ch
		} else if ch != inCh || inLen == 255 {
			if inCh < 256 {
				addPair()
			}
			inCh, inLen = ch, 1
		} else {
			inLen++
		}
	}
	if inCh < 256 {
		addPair()
	}
	if len(cur.data) > 0 {
		finish()
	}
	return blocks
}

// mtfResult is a block's symbol stream ready for Huffman coding.
type mtfResult struct {
	syms      []uint16
	freq      []int32 // per symbol, alphabet size nInUse+2
	nInUse    int
	unseq     [256]byte // sequence number -> byte value
	alphaSize int
}

// mtfEncode turns the BWT output into bzip2's symbols: bytes are renumbered
// in order among the bytes used, each is replaced by its position in a
// move-to-front list, and runs of position 0 are written as their length in
// bijective base 2 with digits RUNA (1) and RUNB (2), least significant first.
// The last symbol is end of block (nInUse+1). Port of generateMTFValues.
func mtfEncode(last []byte, inUse *[256]bool) mtfResult {
	var r mtfResult
	var seq [256]byte
	for i := 0; i < 256; i++ {
		if inUse[i] {
			seq[i] = byte(r.nInUse)
			r.unseq[r.nInUse] = byte(i)
			r.nInUse++
		}
	}
	eob := r.nInUse + 1
	r.alphaSize = r.nInUse + 2
	r.freq = make([]int32, r.alphaSize)
	r.syms = make([]uint16, 0, len(last)+1)
	var yy [256]byte
	for i := 0; i < r.nInUse; i++ {
		yy[i] = byte(i)
	}
	zPend := 0
	flush := func() {
		zPend--
		for {
			if zPend&1 == 1 {
				r.syms = append(r.syms, runB)
				r.freq[runB]++
			} else {
				r.syms = append(r.syms, runA)
				r.freq[runA]++
			}
			if zPend < 2 {
				break
			}
			zPend = (zPend - 2) / 2
		}
		zPend = 0
	}
	for _, b := range last {
		ll := seq[b]
		if yy[0] == ll {
			zPend++
			continue
		}
		if zPend > 0 {
			flush()
		}
		j := 1
		for yy[j] != ll {
			j++
		}
		copy(yy[1:j+1], yy[:j])
		yy[0] = ll
		r.syms = append(r.syms, uint16(j+1))
		r.freq[j+1]++
	}
	if zPend > 0 {
		flush()
	}
	r.syms = append(r.syms, uint16(eob))
	r.freq[eob]++
	return r
}
