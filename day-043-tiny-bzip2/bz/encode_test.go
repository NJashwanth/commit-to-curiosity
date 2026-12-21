package bz

import (
	"bytes"
	"fmt"
	"math/rand"
	"testing"
)

func firstDiff(a, b []byte) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

func TestByteIdenticalToBzip2(t *testing.T) {
	for _, s := range corpus(t, true) {
		levels := []int{1, 2, 3, 4, 5, 6, 7, 8, 9}
		if len(s.data) > 200000 {
			levels = []int{1, 5, 9}
		}
		for _, level := range levels {
			want := refCompress(t, s.data, level)
			e := Encoder{Level: level}
			got := e.Compress(s.data)
			if !bytes.Equal(got, want) {
				t.Errorf("%s -%d: differs at byte %d of %d/%d", s.name, level, firstDiff(got, want), len(got), len(want))
			}
		}
	}
}

func TestPeriodicAndTrickyBlocksMatch(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	unit := make([]byte, 40000)
	for i := range unit {
		unit[i] = byte(rng.Intn(256))
	}
	small := unit[:1000]
	cases := map[string][]byte{
		"random-40k-twice":   bytes.Repeat(unit, 2),
		"random-1k-x50":      bytes.Repeat(small, 50),
		"abc-x300k":          bytes.Repeat([]byte("abc"), 300000),
		"a-x2M":              bytes.Repeat([]byte("a"), 2000000),
		"two-runs":           append(bytes.Repeat([]byte("a"), 99990), bytes.Repeat([]byte("b"), 30)...),
		"block-edge-run":     append(bytes.Repeat([]byte("xy"), 49990), bytes.Repeat([]byte("q"), 200)...),
		"ascending-u16":      ascending(70000),
		"only-runs-of-4":     bytes.Repeat([]byte("aaaabbbb"), 30000),
		"many-tables-random": randText(rng, 300000),
	}
	for name, data := range cases {
		for _, level := range []int{1, 9} {
			want := refCompress(t, data, level)
			got := (&Encoder{Level: level}).Compress(data)
			if !bytes.Equal(got, want) {
				t.Errorf("%s -%d: differs at byte %d", name, level, firstDiff(got, want))
			}
		}
	}
}

func ascending(n int) []byte {
	var b []byte
	for i := 0; len(b) < n; i++ {
		b = append(b, byte(i>>8), byte(i))
	}
	return b
}

func randText(rng *rand.Rand, n int) []byte {
	words := []string{"the", "of", "bzip2", "block", "sort", "huffman", "table", "run", "a", "and", "\n"}
	var b bytes.Buffer
	for b.Len() < n {
		fmt.Fprintf(&b, "%s ", words[rng.Intn(len(words))])
		if rng.Intn(9) == 0 {
			fmt.Fprintf(&b, "%d", rng.Intn(100000))
		}
	}
	return b.Bytes()
}

func TestRoundTripAndBzip2Reads(t *testing.T) {
	for _, s := range corpus(t, false) {
		for _, opts := range []Encoder{{Level: 1}, {Level: 9, Randomise: true}, {Level: 2, Iterations: 1}, {Level: 3, Workers: 4}} {
			e := opts
			comp := e.Compress(s.data)
			got, err := Decompress(comp)
			if err != nil || !bytes.Equal(got, s.data) {
				t.Fatalf("%s %+v: own round trip: %v", s.name, opts, err)
			}
			ref, err := refDecompress(t, comp)
			if err != nil || !bytes.Equal(ref, s.data) {
				t.Fatalf("%s %+v: bzip2 -d: %v", s.name, opts, err)
			}
		}
	}
}

func TestParallelIsIdentical(t *testing.T) {
	data := corpus(t, true)
	big := data[len(data)-1].data
	seq := (&Encoder{Level: 1}).Compress(big)
	for _, w := range []int{2, 3, 8} {
		par := (&Encoder{Level: 1, Workers: w}).Compress(big)
		if !bytes.Equal(seq, par) {
			t.Fatalf("%d workers differ", w)
		}
	}
}

func TestRandomisedBlocksAreFlagged(t *testing.T) {
	data := bytes.Repeat([]byte("randomise me "), 2000)
	var infos []BlockInfo
	d := Decoder{Info: func(b BlockInfo) { infos = append(infos, b) }}
	comp := (&Encoder{Randomise: true}).Compress(data)
	if _, err := d.Decompress(comp); err != nil || len(infos) != 1 || !infos[0].Randomised {
		t.Fatalf("%v %+v", err, infos)
	}
	// Without undoing the flips, the data would differ.
	plain := (&Encoder{}).Compress(data)
	if bytes.Equal(plain, comp) {
		t.Fatal("randomised output should differ")
	}
}

func TestEncoderInfo(t *testing.T) {
	data := corpus(t, true)
	big := data[len(data)-1].data
	var enc, dec []BlockInfo
	comp := (&Encoder{Level: 1, Info: func(b BlockInfo) { enc = append(enc, b) }}).Compress(big)
	if _, err := (&Decoder{Info: func(b BlockInfo) { dec = append(dec, b) }}).Decompress(comp); err != nil {
		t.Fatal(err)
	}
	if len(enc) != len(dec) || len(enc) < 2 {
		t.Fatalf("%d vs %d blocks", len(enc), len(dec))
	}
	for i := range enc {
		e, d := enc[i], dec[i]
		e.Stream = d.Stream
		if e != d {
			t.Fatalf("block %d:\n enc %+v\n dec %+v", i, e, d)
		}
	}
	if (&Encoder{Level: 42}).level() != 9 {
		t.Fatal("default level")
	}
	if !bytes.Equal(Compress(nil), refCompress(t, nil, 9)) {
		t.Fatal("empty input")
	}
}

// Periodic blocks are where the sort's tie order shows up in origPtr. Random
// periodic inputs, small (fallback sort only) and large (main sort first in
// bzip2), with and without runs, must all match.
func TestRandomPeriodicBlocksMatch(t *testing.T) {
	rng := rand.New(rand.NewSource(12))
	for trial := 0; trial < 120; trial++ {
		unit := make([]byte, 1+rng.Intn(40))
		alpha := 1 + rng.Intn(5)
		for i := range unit {
			unit[i] = byte('a' + rng.Intn(alpha))
		}
		total := 100 + rng.Intn(20000)
		if trial%10 == 0 {
			total = 200000 + rng.Intn(400000)
		}
		data := bytes.Repeat(unit, total/len(unit)+1)
		level := 1 + rng.Intn(9)
		want := refCompress(t, data, level)
		got := (&Encoder{Level: level}).Compress(data)
		if !bytes.Equal(got, want) {
			t.Fatalf("unit %q x%d -%d: differs at byte %d", unit, len(data)/len(unit), level, firstDiff(got, want))
		}
	}
}
