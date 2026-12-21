// Package bz reads and writes the bzip2 format.
//
// A .bz2 file is one or more streams. A stream is "BZh" plus a block size
// digit, then blocks, then an end-of-stream marker with the combined CRC.
// Blocks are not byte aligned: each starts with the 48-bit magic 0x314159265359
// (BCD pi) right after the previous one's last bit, and the end marker is the
// 48-bit 0x177245385090 (BCD sqrt(pi)).
package bz

import "errors"

const (
	blockMagic = 0x314159265359
	eosMagic   = 0x177245385090
	groupSize  = 50 // symbols per selector
	maxGroups  = 6
	minGroups  = 2
	maxCodeLen = 20 // decoders accept up to 20 bits
	encMaxLen  = 17 // bzip2 1.0.3 and later never write more than 17
	runA       = 0
	runB       = 1
	// maxSelectors is BZ_MAX_SELECTORS: 2 + 900000 / 50.
	maxSelectors = 2 + 900000/groupSize
)

// Errors a decoder can return.
var (
	ErrHeader       = errors.New("bzip2: bad stream header")
	ErrMagic        = errors.New("bzip2: bad block magic")
	ErrBlockCRC     = errors.New("bzip2: block CRC mismatch")
	ErrStreamCRC    = errors.New("bzip2: combined CRC mismatch")
	ErrData         = errors.New("bzip2: corrupt block data")
	ErrTooBig       = errors.New("bzip2: block larger than its declared size")
	ErrUnexpectedEO = errors.New("bzip2: unexpected end of data")
)

// BlockInfo describes one block as read or written. Bit counts split the
// block's size by section.
type BlockInfo struct {
	Stream     int    // which stream (0 based)
	Index      int    // block number within the stream (0 based)
	BitOffset  int    // position of the block magic in the file
	Bits       int    // total size from magic to last data bit
	CRC        uint32 // stored block CRC
	Randomised bool
	OrigPtr    int
	InUse      int // distinct byte values in the block
	Groups     int
	Selectors  int
	MTFSymbols int // symbols coded, including end of block
	RunSymbols int // RUNA and RUNB symbols among them
	BWTLen     int // bytes after the first run-length stage
	OutLen     int // bytes produced
	// Section sizes in bits.
	HeaderBits   int // magic, CRC, randomised flag, origPtr
	MapBits      int
	SelectorBits int
	TableBits    int
	DataBits     int
}
