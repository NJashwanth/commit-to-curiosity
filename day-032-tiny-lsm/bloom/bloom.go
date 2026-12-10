// Package bloom builds the per-table Bloom filter that lets a lookup skip
// a table without reading any of its blocks.
//
// Each key is hashed once to 64 bits; the k probe positions come from
// double hashing (h1 + i*h2), which keeps the false positive rate of k
// independent hashes (Kirsch and Mitzenmacher). The encoded filter is the
// bit array followed by one byte holding k.
package bloom

import "math"

// Hash is FNV-1a over the key followed by the MurmurHash3 finalizer, so
// that similar keys spread over all 64 bits.
func Hash(key []byte) uint64 {
	h := uint64(14695981039346656037)
	for _, c := range key {
		h ^= uint64(c)
		h *= 1099511628211
	}
	h ^= h >> 33
	h *= 0xff51afd7ed558ccd
	h ^= h >> 33
	h *= 0xc4ceb9fe1a85ec53
	h ^= h >> 33
	return h
}

// K is the number of probes that minimizes false positives for a given
// number of bits per key: bits * ln 2, at least 1 and at most 30.
func K(bitsPerKey int) int {
	k := int(math.Round(float64(bitsPerKey) * math.Ln2))
	return max(1, min(30, k))
}

// TheoreticalFPR is (1 - e^(-k/b))^k for b bits per key and k probes.
func TheoreticalFPR(bitsPerKey int) float64 {
	k := float64(K(bitsPerKey))
	return math.Pow(1-math.Exp(-k/float64(bitsPerKey)), k)
}

// Build encodes a filter over the given key hashes.
func Build(hashes []uint64, bitsPerKey int) []byte {
	k := K(bitsPerKey)
	nbits := max(64, len(hashes)*bitsPerKey)
	nbytes := (nbits + 7) / 8
	nbits = nbytes * 8
	f := make([]byte, nbytes+1)
	for _, h := range hashes {
		h1, h2 := uint32(h), uint32(h>>32)|1
		for i := 0; i < k; i++ {
			bit := (h1 + uint32(i)*h2) % uint32(nbits)
			f[bit/8] |= 1 << (bit % 8)
		}
	}
	f[nbytes] = byte(k)
	return f
}

// Filter is an encoded filter.
type Filter []byte

// MayContain reports whether the key with this hash might be in the set.
// It never returns false for a key that was added.
func (f Filter) MayContain(h uint64) bool {
	if len(f) < 2 {
		return true // no filter: every key may be present
	}
	nbits := uint32(len(f)-1) * 8
	k := int(f[len(f)-1])
	if k == 0 || k > 30 {
		return true
	}
	h1, h2 := uint32(h), uint32(h>>32)|1
	for i := 0; i < k; i++ {
		bit := (h1 + uint32(i)*h2) % nbits
		if f[bit/8]&(1<<(bit%8)) == 0 {
			return false
		}
	}
	return true
}
