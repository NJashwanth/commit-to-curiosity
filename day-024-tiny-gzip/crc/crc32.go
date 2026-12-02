// Package crc implements the IEEE CRC-32 used by gzip (RFC 1952), with a
// table-driven "slicing by 8" update that handles eight bytes per step.
package crc

// Poly is the reversed IEEE polynomial 0x04C11DB7.
const Poly = 0xEDB88320

// tables[0] is the classic byte-at-a-time table. tables[k][b] is the CRC of
// byte b followed by k zero bytes, which lets eight table lookups advance the
// CRC by eight bytes at once.
var tables [8][256]uint32

func init() {
	for i := 0; i < 256; i++ {
		c := uint32(i)
		for j := 0; j < 8; j++ {
			if c&1 != 0 {
				c = c>>1 ^ Poly
			} else {
				c >>= 1
			}
		}
		tables[0][i] = c
	}
	for i := 0; i < 256; i++ {
		c := tables[0][i]
		for k := 1; k < 8; k++ {
			c = tables[0][c&0xff] ^ c>>8
			tables[k][i] = c
		}
	}
}

// Update returns the CRC-32 of p appended to data whose CRC-32 is crc.
func Update(crc uint32, p []byte) uint32 {
	c := ^crc
	for len(p) >= 8 {
		c ^= uint32(p[0]) | uint32(p[1])<<8 | uint32(p[2])<<16 | uint32(p[3])<<24
		c = tables[7][c&0xff] ^ tables[6][c>>8&0xff] ^ tables[5][c>>16&0xff] ^ tables[4][c>>24] ^
			tables[3][p[4]] ^ tables[2][p[5]] ^ tables[1][p[6]] ^ tables[0][p[7]]
		p = p[8:]
	}
	for _, b := range p {
		c = tables[0][byte(c)^b] ^ c>>8
	}
	return ^c
}

// Checksum returns the CRC-32 of p.
func Checksum(p []byte) uint32 { return Update(0, p) }

// Digest accumulates a CRC-32 and a byte count over everything written to it.
type Digest struct {
	Sum  uint32
	Size int64
}

// Write adds p to the digest. It never fails.
func (d *Digest) Write(p []byte) (int, error) {
	d.Sum = Update(d.Sum, p)
	d.Size += int64(len(p))
	return len(p), nil
}
