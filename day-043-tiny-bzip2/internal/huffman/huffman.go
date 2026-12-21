// Package huffman builds and decodes bzip2's Huffman codes.
//
// MakeCodeLengths is a line-by-line port of BZ2_hbMakeCodeLengths from
// bzip2 1.0.8: a binary heap ordered by weight, where each weight carries the
// subtree depth in its low byte so that ties go to the shallower tree, zero
// frequencies count as one, and when a code would exceed maxLen every
// frequency is halved (plus one) and the whole tree is rebuilt. Reproducing it
// exactly is what makes byte-identical output with bzip2 possible.
package huffman

import "errors"

// MaxAlpha is the largest alphabet bzip2 uses: 256 MTF positions, RUNA, RUNB
// and end of block, minus one because position 0 is never sent.
const MaxAlpha = 258

func weightOf(w int32) int32 { return w & ^int32(0xff) }
func depthOf(w int32) int32  { return w & 0xff }
func addWeights(a, b int32) int32 {
	d := depthOf(a)
	if depthOf(b) > d {
		d = depthOf(b)
	}
	return (weightOf(a) + weightOf(b)) | (1 + d)
}

// MakeCodeLengths fills lens with code lengths for freq, none longer than
// maxLen. It returns how many times the tree had to be rebuilt.
func MakeCodeLengths(lens []uint8, freq []int32, maxLen int) int {
	alphaSize := len(freq)
	var heap [MaxAlpha + 2]int32
	var weight [MaxAlpha * 2]int32
	var parent [MaxAlpha * 2]int32
	for i := 0; i < alphaSize; i++ {
		f := freq[i]
		if f == 0 {
			f = 1
		}
		weight[i+1] = f << 8
	}
	rebuilds := 0
	for {
		nNodes := int32(alphaSize)
		nHeap := 0
		heap[0] = 0
		weight[0] = 0
		parent[0] = -2
		upheap := func(z int) {
			zz := z
			tmp := heap[zz]
			for weight[tmp] < weight[heap[zz>>1]] {
				heap[zz] = heap[zz>>1]
				zz >>= 1
			}
			heap[zz] = tmp
		}
		downheap := func(z int) {
			zz := z
			tmp := heap[zz]
			for {
				yy := zz << 1
				if yy > nHeap {
					break
				}
				if yy < nHeap && weight[heap[yy+1]] < weight[heap[yy]] {
					yy++
				}
				if weight[tmp] < weight[heap[yy]] {
					break
				}
				heap[zz] = heap[yy]
				zz = yy
			}
			heap[zz] = tmp
		}
		for i := 1; i <= alphaSize; i++ {
			parent[i] = -1
			nHeap++
			heap[nHeap] = int32(i)
			upheap(nHeap)
		}
		for nHeap > 1 {
			n1 := heap[1]
			heap[1] = heap[nHeap]
			nHeap--
			downheap(1)
			n2 := heap[1]
			heap[1] = heap[nHeap]
			nHeap--
			downheap(1)
			nNodes++
			parent[n1] = nNodes
			parent[n2] = nNodes
			weight[nNodes] = addWeights(weight[n1], weight[n2])
			parent[nNodes] = -1
			nHeap++
			heap[nHeap] = nNodes
			upheap(nHeap)
		}
		tooLong := false
		for i := 1; i <= alphaSize; i++ {
			j := 0
			k := int32(i)
			for parent[k] >= 0 {
				k = parent[k]
				j++
			}
			lens[i-1] = uint8(j)
			if j > maxLen {
				tooLong = true
			}
		}
		if !tooLong {
			return rebuilds
		}
		rebuilds++
		for i := 1; i <= alphaSize; i++ {
			j := weight[i] >> 8
			j = 1 + j/2
			weight[i] = j << 8
		}
	}
}

// AssignCodes gives canonical codes: shorter codes first, and within a length
// in symbol order (BZ2_hbAssignCodes).
func AssignCodes(codes []uint32, lens []uint8) {
	minLen, maxLen := uint8(32), uint8(0)
	for _, l := range lens {
		if l > maxLen {
			maxLen = l
		}
		if l < minLen {
			minLen = l
		}
	}
	vec := uint32(0)
	for n := minLen; n <= maxLen; n++ {
		for i, l := range lens {
			if l == n {
				codes[i] = vec
				vec++
			}
		}
		vec <<= 1
	}
}

// Cost is the number of bits freq costs with code lengths lens.
func Cost(lens []uint8, freq []int32) int64 {
	var c int64
	for i, f := range freq {
		c += int64(f) * int64(lens[i])
	}
	return c
}

const fastBits = 10

// Decoder decodes one table. Codes of up to fastBits bits are found with one
// lookup; longer ones use bzip2's limit/base/perm arrays.
type Decoder struct {
	fast   [1 << fastBits]uint16 // symbol<<5 | length, 0 if longer than fastBits
	limit  [22]int32
	base   [22]int32
	perm   [MaxAlpha]uint16
	minLen int
	maxLen int
}

// ErrBadCode is returned for bit patterns that are not a code.
var ErrBadCode = errors.New("bzip2: invalid Huffman code")

// NewDecoder builds decode tables from code lengths (1..20 each), the way
// BZ2_hbCreateDecodeTables does, plus the fast table.
func NewDecoder(lens []uint8) *Decoder {
	d := &Decoder{minLen: 32}
	for _, l := range lens {
		if int(l) > d.maxLen {
			d.maxLen = int(l)
		}
		if int(l) < d.minLen {
			d.minLen = int(l)
		}
	}
	pp := 0
	for i := d.minLen; i <= d.maxLen; i++ {
		for j, l := range lens {
			if int(l) == i {
				d.perm[pp] = uint16(j)
				pp++
			}
		}
	}
	var count [23]int32
	for _, l := range lens {
		count[l+1]++
	}
	for i := 1; i < 23; i++ {
		count[i] += count[i-1]
	}
	// count[i] is now the number of codes shorter than i.
	vec := int32(0)
	for i := d.minLen; i <= d.maxLen; i++ {
		vec += count[i+1] - count[i]
		d.limit[i] = vec - 1
		vec <<= 1
	}
	for i := d.minLen + 1; i <= d.maxLen; i++ {
		d.base[i] = ((d.limit[i-1] + 1) << 1) - count[i]
	}
	d.base[d.minLen] = 0 - count[d.minLen]
	// Fast table from canonical codes.
	codes := make([]uint32, len(lens))
	AssignCodes(codes, lens)
	for sym, l := range lens {
		if int(l) > fastBits || l == 0 {
			continue
		}
		start := codes[sym] << (fastBits - uint(l))
		n := uint32(1) << (fastBits - uint(l))
		for k := uint32(0); k < n; k++ {
			if start+k < 1<<fastBits {
				d.fast[start+k] = uint16(sym)<<5 | uint16(l)
			}
		}
	}
	return d
}

// Decode takes the next 32 bits of input (left aligned, as from Peek32) and
// returns the symbol and its code length.
func (d *Decoder) Decode(bits uint32) (int, int, error) {
	e := d.fast[bits>>(32-fastBits)]
	if e != 0 {
		return int(e >> 5), int(e & 31), nil
	}
	for n := d.minLen; n <= d.maxLen; n++ {
		v := int32(bits >> (32 - uint(n)))
		if v <= d.limit[n] {
			idx := v - d.base[n]
			if idx < 0 || int(idx) >= MaxAlpha {
				return 0, 0, ErrBadCode
			}
			return int(d.perm[idx]), n, nil
		}
	}
	return 0, 0, ErrBadCode
}
