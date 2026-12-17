// Package sha512 implements SHA-512 (FIPS 180-4), the hash inside Ed25519.
package sha512

import (
	"encoding/binary"
	"math/bits"
)

// Size is the digest length in bytes and BlockSize the block length.
const (
	Size      = 64
	BlockSize = 128
)

// The first 64 bits of the fractional parts of the cube roots of the first
// 80 primes. TestConstants recomputes them.
var k = [80]uint64{
	0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
	0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
	0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
	0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
	0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
	0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
	0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
	0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
	0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
	0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
	0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
	0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
	0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
	0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
	0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
	0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
	0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
	0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
	0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
	0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
}

// The first 64 bits of the fractional parts of the square roots of the
// first 8 primes.
var iv = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

// Digest is a running SHA-512 computation. It satisfies hash.Hash.
type Digest struct {
	h   [8]uint64
	buf [BlockSize]byte
	nb  int    // bytes in buf
	len uint64 // total bytes written (messages over 2^64 bytes are out of scope)
}

// New returns a fresh SHA-512 digest.
func New() *Digest {
	d := &Digest{}
	d.Reset()
	return d
}

// Reset clears the digest.
func (d *Digest) Reset() {
	d.h = iv
	d.nb = 0
	d.len = 0
}

// Size returns 64.
func (d *Digest) Size() int { return Size }

// BlockSize returns 128.
func (d *Digest) BlockSize() int { return BlockSize }

// Write adds p to the running hash. It never fails.
func (d *Digest) Write(p []byte) (int, error) {
	n := len(p)
	d.len += uint64(n)
	if d.nb > 0 {
		c := copy(d.buf[d.nb:], p)
		d.nb += c
		p = p[c:]
		if d.nb == BlockSize {
			block(&d.h, d.buf[:])
			d.nb = 0
		}
	}
	for len(p) >= BlockSize {
		block(&d.h, p[:BlockSize])
		p = p[BlockSize:]
	}
	d.nb += copy(d.buf[:], p)
	return n, nil
}

// Sum appends the digest of everything written so far to b. It does not
// change the running state.
func (d *Digest) Sum(b []byte) []byte {
	c := *d
	// Pad: a 1 bit, zeros, then the bit length as a 128-bit big-endian
	// number, so the total is a multiple of 128 bytes.
	var pad [BlockSize + 16]byte
	pad[0] = 0x80
	n := 1 + (BlockSize+BlockSize-16-1-c.nb)%BlockSize
	binary.BigEndian.PutUint64(pad[n+8:], c.len<<3)
	binary.BigEndian.PutUint64(pad[n:], c.len>>61)
	c.Write(pad[:n+16])
	var out [Size]byte
	for i, v := range c.h {
		binary.BigEndian.PutUint64(out[i*8:], v)
	}
	return append(b, out[:]...)
}

// Sum512 returns the SHA-512 digest of data.
func Sum512(data ...[]byte) [Size]byte {
	d := New()
	for _, p := range data {
		d.Write(p)
	}
	var out [Size]byte
	copy(out[:], d.Sum(nil))
	return out
}

func block(h *[8]uint64, p []byte) {
	var w [80]uint64
	for i := 0; i < 16; i++ {
		w[i] = binary.BigEndian.Uint64(p[i*8:])
	}
	for i := 16; i < 80; i++ {
		s0 := bits.RotateLeft64(w[i-15], -1) ^ bits.RotateLeft64(w[i-15], -8) ^ w[i-15]>>7
		s1 := bits.RotateLeft64(w[i-2], -19) ^ bits.RotateLeft64(w[i-2], -61) ^ w[i-2]>>6
		w[i] = w[i-16] + s0 + w[i-7] + s1
	}
	a, b, c, dd, e, f, g, hh := h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
	for i := 0; i < 80; i++ {
		S1 := bits.RotateLeft64(e, -14) ^ bits.RotateLeft64(e, -18) ^ bits.RotateLeft64(e, -41)
		ch := (e & f) ^ (^e & g)
		t1 := hh + S1 + ch + k[i] + w[i]
		S0 := bits.RotateLeft64(a, -28) ^ bits.RotateLeft64(a, -34) ^ bits.RotateLeft64(a, -39)
		maj := (a & b) ^ (a & c) ^ (b & c)
		t2 := S0 + maj
		hh, g, f, e, dd, c, b, a = g, f, e, dd+t1, c, b, a, t1+t2
	}
	h[0] += a
	h[1] += b
	h[2] += c
	h[3] += dd
	h[4] += e
	h[5] += f
	h[6] += g
	h[7] += hh
}
