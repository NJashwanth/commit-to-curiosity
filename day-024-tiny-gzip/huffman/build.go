// Package huffman builds length-limited Huffman codes and decodes them.
//
// Code lengths come from the package-merge algorithm, which gives the
// optimal prefix code under a maximum length (15 bits for DEFLATE's
// literal/length and distance codes, 7 bits for its code-length code).
// Codes are then assigned canonically, as RFC 1951 section 3.2.2 requires,
// so a decoder only needs the lengths.
package huffman

import (
	"cmp"
	"math/bits"
	"slices"
)

// MaxBits is the longest code DEFLATE allows.
const MaxBits = 15

type pmNode struct {
	weight      int64
	left, right int32 // children for a package, -1 for a leaf
	sym         int32
}

// Lengths returns optimal code lengths for the given symbol frequencies with
// no code longer than maxBits. Symbols with zero frequency get length 0. A
// single used symbol gets length 1. It panics if the used symbols cannot fit
// in maxBits (more than 1<<maxBits of them).
func Lengths(freqs []int, maxBits int) []uint8 {
	lengths := make([]uint8, len(freqs))
	var leaves []pmNode
	for s, f := range freqs {
		if f > 0 {
			leaves = append(leaves, pmNode{weight: int64(f), left: -1, right: -1, sym: int32(s)})
		}
	}
	n := len(leaves)
	switch {
	case n == 0:
		return lengths
	case n == 1:
		lengths[leaves[0].sym] = 1
		return lengths
	case n > 1<<maxBits:
		panic("huffman: too many symbols for maxBits")
	}
	slices.SortFunc(leaves, func(a, b pmNode) int {
		if a.weight != b.weight {
			return cmp.Compare(a.weight, b.weight)
		}
		return cmp.Compare(a.sym, b.sym)
	})
	if huffmanDepths(leaves, lengths, maxBits) {
		return lengths
	}

	// Package-merge: start with the leaves, then maxBits-1 times pair up
	// adjacent items into packages and merge them back with the leaves.
	// Nodes live in one arena; a list is a slice of node indices.
	arena := make([]pmNode, 0, n*(maxBits+1)*2)
	arena = append(arena, leaves...)
	leafIdx := make([]int32, n)
	for i := range leafIdx {
		leafIdx[i] = int32(i)
	}
	list := append([]int32(nil), leafIdx...)
	for level := 1; level < maxBits; level++ {
		next := make([]int32, 0, n+len(list)/2)
		li := 0
		for pi := 0; pi+1 < len(list); pi += 2 {
			a, b := list[pi], list[pi+1]
			w := arena[a].weight + arena[b].weight
			// Leaves of equal weight go before the package.
			for li < n && arena[leafIdx[li]].weight <= w {
				next = append(next, leafIdx[li])
				li++
			}
			arena = append(arena, pmNode{weight: w, left: a, right: b, sym: -1})
			next = append(next, int32(len(arena)-1))
		}
		next = append(next, leafIdx[li:]...)
		list = next
	}
	// The first 2n-2 items of the final list decide the lengths: each
	// symbol's length is the number of times its leaf appears inside them.
	stack := make([]int32, 0, 64)
	for _, it := range list[:2*n-2] {
		stack = append(stack[:0], it)
		for len(stack) > 0 {
			x := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			nd := &arena[x]
			if nd.left < 0 {
				lengths[nd.sym]++
				continue
			}
			stack = append(stack, nd.left, nd.right)
		}
	}
	return lengths
}

// huffmanDepths runs plain Huffman on the sorted leaves with the two-queue
// method (leaves in one queue, merged nodes in another, both already in
// weight order). If no code is longer than maxBits it fills lengths and
// returns true; otherwise the caller falls back to package-merge.
func huffmanDepths(leaves []pmNode, lengths []uint8, maxBits int) bool {
	n := len(leaves)
	weight := make([]int64, 2*n-1)
	parent := make([]int32, 2*n-1)
	for i, lf := range leaves {
		weight[i] = lf.weight
	}
	li, qi, next := 0, n, n
	pick := func() int {
		if li < n && (qi >= next || weight[li] <= weight[qi]) {
			li++
			return li - 1
		}
		qi++
		return qi - 1
	}
	for next < 2*n-1 {
		a, b := pick(), pick()
		weight[next] = weight[a] + weight[b]
		parent[a], parent[b] = int32(next), int32(next)
		next++
	}
	// Depths top-down: the root is last and every parent comes after its
	// children.
	depth := make([]uint8, 2*n-1)
	for i := 2*n - 3; i >= 0; i-- {
		depth[i] = depth[parent[i]] + 1
		if i < n && int(depth[i]) > maxBits {
			return false
		}
	}
	for i, lf := range leaves {
		lengths[lf.sym] = depth[i]
	}
	return true
}

// Canonical returns the canonical codes for the given lengths (RFC 1951
// 3.2.2): shorter codes first, and within one length in symbol order. Codes
// are returned MSB-first, as the RFC writes them.
func Canonical(lengths []uint8) []uint16 {
	var count [MaxBits + 1]int
	for _, l := range lengths {
		count[l]++
	}
	count[0] = 0
	var next [MaxBits + 2]int
	code := 0
	for l := 1; l <= MaxBits; l++ {
		code = (code + count[l-1]) << 1
		next[l] = code
	}
	codes := make([]uint16, len(lengths))
	for s, l := range lengths {
		if l != 0 {
			codes[s] = uint16(next[l])
			next[l]++
		}
	}
	return codes
}

// Reverse returns the low n bits of code in reverse order.
func Reverse(code uint16, n uint8) uint16 {
	return bits.Reverse16(code) >> (16 - n)
}

// Encoder holds the bit-reversed canonical codes for writing to an
// LSB-first bit stream, together with their lengths.
type Encoder struct {
	Codes   []uint16
	Lengths []uint8
}

// NewEncoder builds the canonical code for lengths, bit-reversed so it can
// be written LSB-first.
func NewEncoder(lengths []uint8) *Encoder {
	codes := Canonical(lengths)
	for s, l := range lengths {
		if l != 0 {
			codes[s] = Reverse(codes[s], l)
		}
	}
	return &Encoder{Codes: codes, Lengths: lengths}
}

// Cost returns the number of bits needed to code freqs with lengths.
func Cost(freqs []int, lengths []uint8) int64 {
	var c int64
	for s, f := range freqs {
		c += int64(f) * int64(lengths[s])
	}
	return c
}
