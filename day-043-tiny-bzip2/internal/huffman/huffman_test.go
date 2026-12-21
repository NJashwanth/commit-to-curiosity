package huffman

import (
	"math/rand"
	"sort"
	"testing"
)

// kraft checks that the lengths describe a complete prefix code.
func kraft(lens []uint8) (num, den uint64) {
	den = 1 << 20
	for _, l := range lens {
		num += den >> l
	}
	return
}

func TestLengthsAreCompleteAndBounded(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for trial := 0; trial < 500; trial++ {
		n := 2 + rng.Intn(257)
		freq := make([]int32, n)
		for i := range freq {
			switch rng.Intn(3) {
			case 0:
				freq[i] = 0
			case 1:
				freq[i] = int32(rng.Intn(10))
			default:
				freq[i] = int32(rng.ExpFloat64() * 5000)
			}
		}
		lens := make([]uint8, n)
		MakeCodeLengths(lens, freq, 17)
		num, den := kraft(lens)
		if num != den {
			t.Fatalf("not complete: %d/%d", num, den)
		}
		for _, l := range lens {
			if l < 1 || l > 17 {
				t.Fatalf("length %d", l)
			}
		}
	}
}

// Without the length limit the result must be an optimal Huffman code.
func TestOptimalWhenUnlimited(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for trial := 0; trial < 200; trial++ {
		n := 2 + rng.Intn(60)
		freq := make([]int32, n)
		for i := range freq {
			freq[i] = 1 + int32(rng.Intn(1000))
		}
		lens := make([]uint8, n)
		MakeCodeLengths(lens, freq, 64)
		// Optimal cost by the classic merge.
		w := make([]int64, n)
		for i, f := range freq {
			w[i] = int64(f)
		}
		var opt int64
		for len(w) > 1 {
			sort.Slice(w, func(a, b int) bool { return w[a] < w[b] })
			s := w[0] + w[1]
			opt += s
			w = append([]int64{s}, w[2:]...)
		}
		if Cost(lens, freq) != opt {
			t.Fatalf("cost %d want %d", Cost(lens, freq), opt)
		}
	}
}

func TestLengthLimitRebuilds(t *testing.T) {
	// Fibonacci frequencies make the deepest possible tree.
	freq := make([]int32, 30)
	a, b := int32(1), int32(1)
	for i := range freq {
		freq[i] = a
		a, b = b, a+b
	}
	lens := make([]uint8, 30)
	if r := MakeCodeLengths(lens, freq, 64); r != 0 {
		t.Fatal("no rebuild expected")
	}
	max := uint8(0)
	for _, l := range lens {
		if l > max {
			max = l
		}
	}
	if max != 29 {
		t.Fatalf("fibonacci depth %d", max)
	}
	if r := MakeCodeLengths(lens, freq, 17); r == 0 {
		t.Fatal("expected a rebuild")
	}
	for _, l := range lens {
		if l > 17 {
			t.Fatal("too long")
		}
	}
}

func TestTieBreakByDepth(t *testing.T) {
	// Four equal weights: depth tie-breaking gives a balanced tree.
	lens := make([]uint8, 4)
	MakeCodeLengths(lens, []int32{5, 5, 5, 5}, 17)
	for _, l := range lens {
		if l != 2 {
			t.Fatalf("%v", lens)
		}
	}
	// Zero frequencies count as one.
	MakeCodeLengths(lens, []int32{0, 0, 0, 0}, 17)
	for _, l := range lens {
		if l != 2 {
			t.Fatalf("%v", lens)
		}
	}
}

func TestCanonicalCodesAndDecode(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for trial := 0; trial < 300; trial++ {
		n := 2 + rng.Intn(257)
		freq := make([]int32, n)
		for i := range freq {
			freq[i] = int32(rng.ExpFloat64() * float64(1+rng.Intn(5000))) // totals stay under 2^23 like a real block
		}
		lens := make([]uint8, n)
		MakeCodeLengths(lens, freq, 17+rng.Intn(4))
		codes := make([]uint32, n)
		AssignCodes(codes, lens)
		d := NewDecoder(lens)
		for sym := 0; sym < n; sym++ {
			bits := codes[sym]<<(32-uint(lens[sym])) | uint32(rng.Intn(1<<16))>>uint(lens[sym])
			got, l, err := d.Decode(bits)
			if err != nil || got != sym || l != int(lens[sym]) {
				t.Fatalf("sym %d len %d: got %d %d %v", sym, lens[sym], got, l, err)
			}
		}
	}
}

func TestDecodeIncompleteCode(t *testing.T) {
	// Lengths 1 and 2 leave code 11 unused: it must not decode.
	d := NewDecoder([]uint8{1, 2})
	if _, _, err := d.Decode(0xC0000000); err != ErrBadCode {
		t.Fatal("expected bad code")
	}
	// Long codes go through the slow path.
	lens := []uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 20}
	d = NewDecoder(lens)
	codes := make([]uint32, len(lens))
	AssignCodes(codes, lens)
	for s := range lens {
		got, _, err := d.Decode(codes[s] << (32 - uint(lens[s])))
		if err != nil || got != s {
			t.Fatalf("sym %d got %d %v", s, got, err)
		}
	}
}
