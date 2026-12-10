package bloom

import (
	"fmt"
	"math"
	"testing"
)

func TestNoFalseNegativesAndFPRNearTheory(t *testing.T) {
	for _, bits := range []int{4, 8, 10, 16} {
		const n = 20000
		hashes := make([]uint64, n)
		for i := range hashes {
			hashes[i] = Hash([]byte(fmt.Sprintf("key%08d", i)))
		}
		f := Filter(Build(hashes, bits))
		for _, h := range hashes {
			if !f.MayContain(h) {
				t.Fatal("false negative")
			}
		}
		fp := 0
		const probes = 100000
		for i := 0; i < probes; i++ {
			if f.MayContain(Hash([]byte(fmt.Sprintf("miss%08d", i)))) {
				fp++
			}
		}
		got, want := float64(fp)/probes, TheoreticalFPR(bits)
		if math.Abs(got-want) > want*0.25+0.001 {
			t.Fatalf("bits %d: fpr %.4f, theory %.4f", bits, got, want)
		}
	}
}

func TestEdges(t *testing.T) {
	if K(0) != 1 || K(100) != 30 || K(10) != 7 {
		t.Fatal("K")
	}
	if !Filter(nil).MayContain(1) || !Filter([]byte{0xff, 0}).MayContain(1) || !Filter([]byte{0, 31}).MayContain(1) {
		t.Fatal("degenerate filters must say maybe")
	}
	f := Filter(Build(nil, 10))
	if f.MayContain(Hash([]byte("x"))) {
		t.Fatal("empty filter matched")
	}
	if Hash([]byte("a")) == Hash([]byte("b")) {
		t.Fatal("hash")
	}
}
