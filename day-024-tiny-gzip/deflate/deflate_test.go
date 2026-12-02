package deflate

import (
	"bytes"
	"compress/flate"
	"errors"
	"io"
	"math/rand"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/inflate"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/corpus"
)

func compress(t testing.TB, in []byte, level, chunk int) ([]byte, *Writer) {
	t.Helper()
	var buf bytes.Buffer
	w, err := NewWriter(&buf, level)
	if err != nil {
		t.Fatal(err)
	}
	for p := in; len(p) > 0; {
		n := min(chunk, len(p))
		if _, err := w.Write(p[:n]); err != nil {
			t.Fatal(err)
		}
		p = p[n:]
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if w.BitsWritten() != int64(buf.Len())*8 {
		t.Fatalf("BitsWritten %d for %d bytes", w.BitsWritten(), buf.Len())
	}
	return buf.Bytes(), w
}

func edgeCases() map[string][]byte {
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	rng := rand.New(rand.NewSource(1))
	block := make([]byte, 32768)
	rng.Read(block)
	far := append(append([]byte{}, block...), block[:5000]...)
	return map[string][]byte{
		"empty":       {},
		"one":         {'q'},
		"all256":      all,
		"repetitive":  bytes.Repeat([]byte("abcdefgh"), 50000),
		"random":      corpus.Random(200000, 2),
		"run258":      bytes.Repeat([]byte{'x'}, 258),
		"run259":      bytes.Repeat([]byte{'x'}, 259),
		"match32768":  far,
		"prose":       corpus.Prose(300000, 3),
		"zeros":       corpus.Zeros(1 << 20),
		"randomLarge": corpus.Random(70000, 4), // more than one stored chunk
	}
}

func TestRoundTripWithOwnInflateAndCompressFlate(t *testing.T) {
	for name, in := range edgeCases() {
		for _, level := range []int{1, 2, 4, 6, 9} {
			out, _ := compress(t, in, level, 10007)
			var got bytes.Buffer
			if _, err := inflate.Inflate(bitio.NewReader(bytes.NewReader(out)), &got, nil); err != nil {
				t.Fatalf("%s level %d: own inflate: %v", name, level, err)
			}
			if !bytes.Equal(got.Bytes(), in) {
				t.Fatalf("%s level %d: own inflate output differs", name, level)
			}
			oracle, err := io.ReadAll(flate.NewReader(bytes.NewReader(out)))
			if err != nil {
				t.Fatalf("%s level %d: compress/flate: %v", name, level, err)
			}
			if !bytes.Equal(oracle, in) {
				t.Fatalf("%s level %d: compress/flate output differs", name, level)
			}
		}
	}
}

func TestBlockCostsAreExact(t *testing.T) {
	in := append(corpus.Prose(200000, 8), corpus.Random(100000, 9)...)
	out, w := compress(t, in, 6, 1<<16)
	var infos []inflate.BlockInfo
	if _, err := inflate.Inflate(bitio.NewReader(bytes.NewReader(out)), io.Discard,
		func(b inflate.BlockInfo) { infos = append(infos, b) }); err != nil {
		t.Fatal(err)
	}
	// Stored blocks over 65535 bytes are split into several on the wire.
	i := 0
	for _, st := range w.Blocks {
		if st.Bits != st.Cost[st.Type] {
			t.Fatalf("block priced at %d bits but wrote %d", st.Cost[st.Type], st.Bits)
		}
		var bits int64
		for left := true; left; {
			b := infos[i]
			if b.Type != st.Type {
				t.Fatalf("block %d: wrote type %d, decoder saw %d", i, st.Type, b.Type)
			}
			bits += b.TotalBits
			i++
			left = b.Type == inflate.Stored && i < len(infos) && infos[i-1].StoredLen == maxStored && !b.Final
		}
		if bits != st.Bits {
			t.Fatalf("decoder measured %d bits, writer %d", bits, st.Bits)
		}
	}
	if i != len(infos) {
		t.Fatalf("%d decoded blocks, %d accounted", len(infos), i)
	}
}

func TestBlockTypeChoice(t *testing.T) {
	types := func(in []byte) map[int]int {
		_, w := compress(t, in, 6, len(in)+1)
		m := map[int]int{}
		for _, b := range w.Blocks {
			m[b.Type]++
			if b.Cost[b.Type] > b.Cost[0] || b.Cost[b.Type] > b.Cost[1] || b.Cost[b.Type] > b.Cost[2] {
				t.Fatalf("did not pick the cheapest: %+v", b)
			}
		}
		return m
	}
	if m := types(corpus.Random(50000, 1)); m[inflate.Stored] == 0 {
		t.Fatalf("random data should be stored: %v", m)
	}
	if m := types([]byte("hello, hello, hello")); m[inflate.Fixed] != 1 {
		t.Fatalf("short text should use the fixed code: %v", m)
	}
	if m := types(corpus.Prose(100000, 1)); m[inflate.Dynamic] == 0 {
		t.Fatalf("prose should use dynamic blocks: %v", m)
	}
}

func TestBlockSplitting(t *testing.T) {
	in := corpus.Prose(500000, 4)
	_, w := compress(t, in, 6, 4096)
	if len(w.Blocks) < 3 {
		t.Fatalf("only %d blocks", len(w.Blocks))
	}
	total := 0
	for _, b := range w.Blocks {
		if b.Tokens > BlockTokens || b.Bytes > BlockBytes+258 {
			t.Fatalf("block too large: %+v", b)
		}
		total += b.Bytes
	}
	if total != len(in) || w.In != int64(len(in)) {
		t.Fatalf("blocks cover %d of %d bytes", total, len(in))
	}
	// Long runs hit the byte limit before the token limit.
	_, w = compress(t, corpus.Zeros(1<<20), 1, 1<<20)
	if len(w.Blocks) < 4 {
		t.Fatalf("zeros: %d blocks", len(w.Blocks))
	}
}

func TestStoredCost(t *testing.T) {
	// 3 header bits + 5 padding + 32 length bits + data, from bit 0.
	if c := storedCost(0, 10); c != 3+5+32+80 {
		t.Fatalf("got %d", c)
	}
	// Starting at bit 5, the header fills the byte exactly.
	if c := storedCost(5, 0); c != 3+0+32 {
		t.Fatalf("got %d", c)
	}
	if c := storedCost(0, 65536); c != 3+5+32*2+8+65536*8 {
		t.Fatalf("two chunks: got %d", c)
	}
}

func TestRunLengths(t *testing.T) {
	lens := append(append(append([]uint8{8, 8, 8, 8, 8, 8, 8, 8, 8}, make([]uint8, 150)...), 5, 5), make([]uint8, 4)...)
	rle := runLengths(lens)
	var got []uint8
	for _, s := range rle {
		switch s.sym {
		case 16:
			for i := 0; i < int(s.extra)+3; i++ {
				got = append(got, got[len(got)-1])
			}
		case 17:
			got = append(got, make([]uint8, int(s.extra)+3)...)
		case 18:
			got = append(got, make([]uint8, int(s.extra)+11)...)
		default:
			got = append(got, s.sym)
		}
	}
	if !bytes.Equal(got, lens) {
		t.Fatalf("rle round trip: %v", got)
	}
	// 8, 16(6), 16(2)... must use 16 and 18 and 17.
	seen := map[uint8]bool{}
	for _, s := range rle {
		seen[s.sym] = true
	}
	if !seen[16] || !seen[17] || !seen[18] {
		t.Fatalf("expected codes 16, 17 and 18: %v", rle)
	}
}

func TestDistCodeTable(t *testing.T) {
	for d := 1; d <= inflate.MaxDistance; d++ {
		c := distCode(d)
		base := int(inflate.DistBase[c])
		if d < base || d >= base+1<<inflate.DistExtra[c] {
			t.Fatalf("distance %d mapped to code %d", d, c)
		}
	}
	for l := 3; l <= 258; l++ {
		c := lengthCode[l-3]
		base := int(inflate.LengthBase[c])
		if l < base || (l >= base+1<<inflate.LengthExtra[c] && c != 28) || (l == 258 && c != 28) {
			t.Fatalf("length %d mapped to code %d", l, c)
		}
	}
}

type failWriter struct{ after int }

func (f *failWriter) Write(p []byte) (int, error) {
	if f.after <= 0 {
		return 0, errors.New("disk full")
	}
	f.after--
	return len(p), nil
}

func TestErrors(t *testing.T) {
	if _, err := NewWriter(io.Discard, 0); err == nil {
		t.Fatal("level 0 accepted")
	}
	w, _ := NewWriter(&failWriter{}, 6)
	in := corpus.Random(1<<20, 3)
	if _, err := w.Write(in); err == nil {
		t.Fatal("want write error")
	}
	if err := w.Close(); err == nil {
		t.Fatal("want close error")
	}
	if err := w.Close(); err == nil {
		t.Fatal("second Close should repeat the error")
	}
	if _, err := w.Write([]byte("x")); !errors.Is(err, ErrClosed) {
		t.Fatalf("want ErrClosed, got %v", err)
	}
	w, _ = NewWriter(&failWriter{}, 6)
	w.Write([]byte("short"))
	if err := w.Close(); err == nil {
		t.Fatal("want error flushing final block")
	}
	w, _ = NewWriter(&failWriter{after: 1}, 6)
	w.Write(corpus.Prose(1<<20, 1))
	if err := w.Close(); err == nil {
		t.Fatal("want error from huffman block flush")
	}
}

func BenchmarkCompress(b *testing.B) {
	in := corpus.Prose(1<<20, 5)
	for _, level := range []int{1, 6, 9} {
		b.Run(string(rune('0'+level)), func(b *testing.B) {
			b.SetBytes(int64(len(in)))
			for i := 0; i < b.N; i++ {
				w, _ := NewWriter(io.Discard, level)
				w.Write(in)
				w.Close()
			}
		})
	}
}
