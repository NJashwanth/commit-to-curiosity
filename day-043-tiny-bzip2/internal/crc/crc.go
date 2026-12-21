// Package crc implements the CRC-32 that bzip2 uses: polynomial 0x04C11DB7,
// processed most significant bit first (unlike zlib's reflected CRC-32),
// with an initial value of all ones and a final complement.
package crc

// Table is the byte-at-a-time table, built at start-up.
var Table [256]uint32

func init() {
	for i := 0; i < 256; i++ {
		c := uint32(i) << 24
		for k := 0; k < 8; k++ {
			if c&0x80000000 != 0 {
				c = c<<1 ^ 0x04C11DB7
			} else {
				c <<= 1
			}
		}
		Table[i] = c
	}
}

// Init is the starting register value.
const Init uint32 = 0xFFFFFFFF

// UpdateByte feeds one byte into a running (unfinalised) CRC.
func UpdateByte(c uint32, b byte) uint32 {
	return c<<8 ^ Table[byte(c>>24)^b]
}

// Update feeds a slice into a running CRC.
func Update(c uint32, p []byte) uint32 {
	for _, b := range p {
		c = c<<8 ^ Table[byte(c>>24)^b]
	}
	return c
}

// UpdateRun feeds n copies of b into a running CRC.
func UpdateRun(c uint32, b byte, n int) uint32 {
	for ; n > 0; n-- {
		c = c<<8 ^ Table[byte(c>>24)^b]
	}
	return c
}

// Finish returns the final CRC value from a running register.
func Finish(c uint32) uint32 { return ^c }

// Checksum is the whole CRC of p.
func Checksum(p []byte) uint32 { return Finish(Update(Init, p)) }

// Combine folds a block CRC into the stream's combined CRC the way bzip2 does:
// rotate left by one, then xor.
func Combine(combined, block uint32) uint32 {
	return (combined<<1 | combined>>31) ^ block
}
