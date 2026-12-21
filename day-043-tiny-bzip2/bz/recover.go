package bz

import (
	"tinybzip2/internal/bitio"
	"tinybzip2/internal/crc"
)

// Piece is one block found by Recover.
type Piece struct {
	BitOffset int    // where its magic starts
	Bits      int    // up to the next magic
	CRC       uint32 // stored CRC
	OK        bool   // decoded and its CRC matched
	Data      []byte // decoded bytes when OK
	Err       error
}

// Recover does what bzip2recover does, and then decodes: it scans every bit
// offset for block and end magics, cuts the file into pieces between them,
// wraps each piece in its own one-block stream (header, block, end marker
// whose combined CRC is just the block CRC) and decodes it. A damaged block
// only loses itself; every other block comes back.
func Recover(data []byte) []Piece {
	level := byte('9')
	if len(data) >= 4 && data[3] >= '1' && data[3] <= '9' {
		level = data[3]
	}
	type mark struct {
		pos   int
		block bool
	}
	var marks []mark
	var win uint64
	const mask = 1<<48 - 1
	for i := 0; i < len(data)*8; i++ {
		bit := uint64(data[i>>3]>>(7-uint(i&7))) & 1
		win = (win<<1 | bit) & mask
		if i >= 47 {
			switch win {
			case blockMagic:
				marks = append(marks, mark{i - 47, true})
			case eosMagic:
				marks = append(marks, mark{i - 47, false})
			}
		}
	}
	var pieces []Piece
	for k, m := range marks {
		if !m.block {
			continue
		}
		end := len(data) * 8
		if k+1 < len(marks) {
			end = marks[k+1].pos
		}
		p := Piece{BitOffset: m.pos, Bits: end - m.pos}
		r := bitio.NewReaderAt(data, m.pos+48)
		c, _ := r.ReadBits(32)
		p.CRC = c
		var w bitio.Writer
		w.WriteBits(24, 'B'<<16|'Z'<<8|'h')
		w.WriteBits(8, uint32(level))
		src := bitio.NewReaderAt(data, m.pos)
		for left := p.Bits; left > 0; {
			n := min(left, 32)
			v, _ := src.ReadBits(uint(n))
			w.WriteBits(uint(n), v)
			left -= n
		}
		w.WriteBits(24, eosMagic>>24)
		w.WriteBits(24, eosMagic&0xFFFFFF)
		w.WriteUint32(crc.Combine(0, p.CRC))
		w.Flush()
		out, err := Decompress(w.Bytes())
		if err == nil {
			p.OK, p.Data = true, out
		} else {
			p.Err = err
		}
		pieces = append(pieces, p)
	}
	return pieces
}
