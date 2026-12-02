package inflate

import (
	"bytes"
	"compress/flate"
	"errors"
	"io"
	"math/rand"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/huffman"
)

func inflateBytes(t testing.TB, data []byte) ([]byte, error) {
	t.Helper()
	var out bytes.Buffer
	n, err := Inflate(bitio.NewReader(bytes.NewReader(data)), &out, nil)
	if err == nil && n != int64(out.Len()) {
		t.Fatalf("returned %d bytes but wrote %d", n, out.Len())
	}
	return out.Bytes(), err
}

// samples returns inputs that exercise literals, short and long matches,
// overlapping copies and incompressible data.
func samples() map[string][]byte {
	rng := rand.New(rand.NewSource(42))
	random := make([]byte, 100000)
	rng.Read(random)
	var text strings.Builder
	words := []string{"the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "gzip", "huffman", "window", "\n"}
	for text.Len() < 300000 {
		text.WriteString(words[rng.Intn(len(words))])
		text.WriteByte(' ')
	}
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	return map[string][]byte{
		"empty":   {},
		"one":     {'x'},
		"all256":  all,
		"run":     bytes.Repeat([]byte{'a'}, 100000),
		"random":  random,
		"text":    []byte(text.String()),
		"mixed":   append(append([]byte(text.String()[:50000]), random[:20000]...), bytes.Repeat([]byte("abc"), 30000)...),
		"run258":  bytes.Repeat([]byte{'z'}, 259),
		"twoByte": bytes.Repeat([]byte("ab"), 70000),
	}
}

func TestOracleCompressFlateAllLevels(t *testing.T) {
	for name, in := range samples() {
		for level := flate.HuffmanOnly; level <= flate.BestCompression; level++ {
			var buf bytes.Buffer
			fw, _ := flate.NewWriter(&buf, level)
			fw.Write(in)
			fw.Close()
			got, err := inflateBytes(t, buf.Bytes())
			if err != nil {
				t.Fatalf("%s level %d: %v", name, level, err)
			}
			if !bytes.Equal(got, in) {
				t.Fatalf("%s level %d: output differs", name, level)
			}
		}
	}
}

func TestOracleFlateSyncFlush(t *testing.T) {
	// Flush makes compress/flate emit empty stored blocks mid-stream.
	in := samples()["text"]
	var buf bytes.Buffer
	fw, _ := flate.NewWriter(&buf, 6)
	for i := 0; i < len(in); i += 7000 {
		fw.Write(in[i:min(i+7000, len(in))])
		fw.Flush()
	}
	fw.Close()
	got, err := inflateBytes(t, buf.Bytes())
	if err != nil || !bytes.Equal(got, in) {
		t.Fatalf("sync-flushed stream: %v", err)
	}
}

// skipGzipHeader returns the DEFLATE payload of a gzip file written by
// `gzip -n` (10-byte header, no optional fields, 8-byte trailer).
func skipGzipHeader(t *testing.T, gz []byte) []byte {
	if len(gz) < 18 || gz[0] != 0x1f || gz[1] != 0x8b || gz[3] != 0 {
		t.Fatalf("unexpected gzip header % x", gz[:10])
	}
	return gz[10 : len(gz)-8]
}

func TestOracleSystemGzip(t *testing.T) {
	gzip, err := exec.LookPath("gzip")
	if err != nil {
		t.Skip("gzip binary not found")
	}
	for name, in := range samples() {
		for _, lvl := range []string{"-1", "-6", "-9"} {
			cmd := exec.Command(gzip, "-c", "-n", lvl)
			cmd.Stdin = bytes.NewReader(in)
			gz, err := cmd.Output()
			if err != nil {
				t.Fatal(err)
			}
			got, err := inflateBytes(t, skipGzipHeader(t, gz))
			if err != nil || !bytes.Equal(got, in) {
				t.Fatalf("%s gzip %s: %v", name, lvl, err)
			}
		}
	}
}

func TestNewReader(t *testing.T) {
	in := samples()["mixed"]
	var buf bytes.Buffer
	fw, _ := flate.NewWriter(&buf, 9)
	fw.Write(in)
	fw.Close()
	r := NewReader(&buf)
	got, err := io.ReadAll(r)
	if err != nil || !bytes.Equal(got, in) {
		t.Fatalf("NewReader: %v", err)
	}
	r.Close()

	r = NewReader(bytes.NewReader([]byte{0xff}))
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("want error from corrupt stream")
	}
}

// streamWriter writes hand-built blocks with the fixed code.
type streamWriter struct {
	buf bytes.Buffer
	bw  *bitio.Writer
	lit *huffman.Encoder
	dst *huffman.Encoder
}

func newStreamWriter() *streamWriter {
	s := &streamWriter{lit: huffman.NewEncoder(FixedLitLengths()), dst: huffman.NewEncoder(FixedDistLengths())}
	s.bw = bitio.NewWriter(&s.buf)
	return s
}

func (s *streamWriter) bits(v, n int) { s.bw.WriteBits(uint32(v), uint(n)) }
func (s *streamWriter) sym(e *huffman.Encoder, v int) {
	s.bw.WriteBits(uint32(e.Codes[v]), uint(e.Lengths[v]))
}

func (s *streamWriter) match(length, dist int) {
	for i := len(LengthBase) - 1; i >= 0; i-- {
		if int(LengthBase[i]) <= length {
			s.sym(s.lit, 257+i)
			s.bits(length-int(LengthBase[i]), int(LengthExtra[i]))
			break
		}
	}
	for i := len(DistBase) - 1; i >= 0; i-- {
		if int(DistBase[i]) <= dist {
			s.sym(s.dst, i)
			s.bits(dist-int(DistBase[i]), int(DistExtra[i]))
			break
		}
	}
}

func (s *streamWriter) bytes() []byte {
	s.bw.AlignToByte()
	s.bw.Flush()
	return s.buf.Bytes()
}

func TestMatchExactly32768Back(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	head := make([]byte, 32768)
	rng.Read(head)
	s := newStreamWriter()
	s.bits(0b011, 3) // final, fixed
	for _, b := range head {
		s.sym(s.lit, int(b))
	}
	s.match(258, 32768)
	s.match(3, 1)
	s.sym(s.lit, EndOfBlock)
	got, err := inflateBytes(t, s.bytes())
	if err != nil {
		t.Fatal(err)
	}
	want := append(append([]byte{}, head...), head[:258]...)
	want = append(want, bytes.Repeat(want[len(want)-1:], 3)...)
	if !bytes.Equal(got, want) {
		t.Fatal("output differs")
	}
}

func TestStoredBlocks(t *testing.T) {
	s := newStreamWriter()
	s.bits(0b000, 3) // not final, stored
	s.bw.AlignToByte()
	s.bw.WriteBytes([]byte{5, 0, 0xfa, 0xff, 'h', 'e', 'l', 'l', 'o'})
	s.bits(0b001, 3) // final, stored, empty
	s.bw.AlignToByte()
	s.bw.WriteBytes([]byte{0, 0, 0xff, 0xff})
	var infos []BlockInfo
	var out bytes.Buffer
	_, err := Inflate(bitio.NewReader(bytes.NewReader(s.bytes())), &out, func(b BlockInfo) { infos = append(infos, b) })
	if err != nil || out.String() != "hello" {
		t.Fatalf("got %q %v", out.String(), err)
	}
	if len(infos) != 2 || infos[0].Type != Stored || infos[0].StoredLen != 5 || !infos[1].Final || infos[0].TotalBits != 80 {
		t.Fatalf("infos %+v", infos)
	}
}

func TestLargeStoredStream(t *testing.T) {
	in := make([]byte, 600000)
	rand.New(rand.NewSource(2)).Read(in)
	var buf bytes.Buffer
	fw, _ := flate.NewWriter(&buf, flate.NoCompression)
	fw.Write(in)
	fw.Close()
	got, err := inflateBytes(t, buf.Bytes())
	if err != nil || !bytes.Equal(got, in) {
		t.Fatalf("stored stream: %v", err)
	}
}

func TestBlockInfoDynamic(t *testing.T) {
	in := samples()["text"]
	var buf bytes.Buffer
	fw, _ := flate.NewWriter(&buf, 6)
	fw.Write(in)
	fw.Close()
	var infos []BlockInfo
	var out bytes.Buffer
	if _, err := Inflate(bitio.NewReader(&buf), &out, func(b BlockInfo) { infos = append(infos, b) }); err != nil {
		t.Fatal(err)
	}
	var total int64
	sawDynamic := false
	for _, b := range infos {
		total += b.OutBytes
		if b.Type == Dynamic {
			sawDynamic = true
			if len(b.LitLengths) != b.HLIT || len(b.DistLengths) != b.HDIST || len(b.CodeLenLengths) != 19 {
				t.Fatalf("bad dynamic info %+v", b)
			}
			if int64(b.Literals)+b.MatchBytes != b.OutBytes {
				t.Fatal("literal and match bytes do not add up")
			}
			if b.HeaderBits <= 17 || b.TotalBits <= b.HeaderBits {
				t.Fatal("bad bit counts")
			}
		}
	}
	if !sawDynamic || total != int64(len(in)) || !infos[len(infos)-1].Final {
		t.Fatalf("infos do not cover the output: %d blocks", len(infos))
	}
}

func expectCorrupt(t *testing.T, name string, data []byte, substr string) {
	t.Helper()
	_, err := inflateBytes(t, data)
	var ce *CorruptError
	if !errors.As(err, &ce) {
		t.Fatalf("%s: want CorruptError, got %v", name, err)
	}
	if !strings.Contains(ce.Error(), substr) {
		t.Fatalf("%s: error %q does not mention %q", name, ce.Error(), substr)
	}
}

func TestCorruptInputs(t *testing.T) {
	// Reserved block type.
	expectCorrupt(t, "btype3", []byte{0b111}, "reserved")

	// Stored length complement mismatch.
	expectCorrupt(t, "nlen", []byte{0x01, 5, 0, 0, 0}, "complement")

	// Distance too far back: one literal, then a match at distance 2.
	s := newStreamWriter()
	s.bits(0b011, 3)
	s.sym(s.lit, 'a')
	s.match(3, 2)
	s.sym(s.lit, EndOfBlock)
	expectCorrupt(t, "far", s.bytes(), "further back")

	// Fixed code symbols that exist in the code but not in the alphabet.
	s = newStreamWriter()
	s.bits(0b011, 3)
	s.sym(s.lit, 286)
	expectCorrupt(t, "lit286", s.bytes(), "literal/length symbol 286")
	s = newStreamWriter()
	s.bits(0b011, 3)
	s.sym(s.lit, 'a')
	s.sym(s.lit, 257)
	s.sym(s.dst, 30)
	expectCorrupt(t, "dist30", s.bytes(), "distance symbol 30")

	// Dynamic header with HLIT = 287 (field value 30).
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(30, 5)
	s.bits(0, 5)
	s.bits(0, 4)
	expectCorrupt(t, "hlit", s.bytes(), "HLIT")
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(0, 5)
	s.bits(30, 5)
	s.bits(0, 4)
	expectCorrupt(t, "hdist", s.bytes(), "HDIST")

	// Code-length code that is over-subscribed (three codes of length 1).
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(0, 5)
	s.bits(0, 5)
	s.bits(0, 4) // 4 code-length lengths: symbols 16,17,18,0
	s.bits(1, 3)
	s.bits(1, 3)
	s.bits(1, 3)
	s.bits(0, 3)
	expectCorrupt(t, "clcode", s.bytes(), "code-length code")

	// Repeat code 16 as the very first symbol. Code-length code: symbols
	// 0 and 16 with length 1 each, so 0 = "0" and 16 = "1".
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(0, 5)
	s.bits(0, 5)
	s.bits(0, 4)
	s.bits(1, 3) // 16
	s.bits(0, 3) // 17
	s.bits(0, 3) // 18
	s.bits(1, 3) // 0
	s.bits(1, 1) // symbol 16
	expectCorrupt(t, "rep16", s.bytes(), "no previous length")

	// Code 18 that repeats past the end: 258 lengths, then 138 zeros twice.
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(0, 5)
	s.bits(0, 5)
	s.bits(0, 4)
	s.bits(0, 3) // 16
	s.bits(0, 3) // 17
	s.bits(1, 3) // 18 = "1" (after 0 = "0" in canonical order)
	s.bits(1, 3) // 0  = "0"
	s.bits(1, 1)
	s.bits(127, 7) // 138 zeros
	s.bits(1, 1)
	s.bits(127, 7) // 138 more: runs past 258
	expectCorrupt(t, "rep18", s.bytes(), "past the end")

	// All literal/length lengths zero: no end-of-block code.
	s = newStreamWriter()
	s.bits(0b101, 3)
	s.bits(0, 5)
	s.bits(0, 5)
	s.bits(0, 4)
	s.bits(0, 3)
	s.bits(0, 3)
	s.bits(1, 3)
	s.bits(1, 3)
	s.bits(1, 1)
	s.bits(127, 7) // 138 zeros
	s.bits(1, 1)
	s.bits(108, 7) // 119 zeros: 257 so far
	s.bits(0, 1)   // one more zero (the distance length)
	expectCorrupt(t, "noeob", s.bytes(), "end-of-block")
}

func TestBitFlipsNeverPanic(t *testing.T) {
	var b bytes.Buffer
	fw, _ := flate.NewWriter(&b, 9)
	fw.Write(bytes.Repeat([]byte("ab"), 10))
	fw.Close()
	data := b.Bytes()
	// Flip bits all over the stream; every outcome must be a clean error or
	// valid output, never a panic.
	for i := 0; i < len(data)*8; i++ {
		c := append([]byte{}, data...)
		c[i/8] ^= 1 << (i % 8)
		inflateBytes(t, c)
	}
}

func TestTruncatedEverywhere(t *testing.T) {
	for name, in := range samples() {
		if len(in) > 1000 {
			in = in[:1000]
		}
		for _, level := range []int{0, 1, 9} {
			var buf bytes.Buffer
			fw, _ := flate.NewWriter(&buf, level)
			fw.Write(in)
			fw.Close()
			full := buf.Bytes()
			for cut := 0; cut < len(full); cut++ {
				_, err := inflateBytes(t, full[:cut])
				if err == nil {
					// compress/flate may end with an empty final stored
					// block; cutting into nothing but padding is fine only
					// if output is complete, which it cannot be before the
					// final block header.
					t.Fatalf("%s level %d cut %d/%d: no error", name, level, cut, len(full))
				}
				if !errors.Is(err, io.ErrUnexpectedEOF) {
					var ce *CorruptError
					if !errors.As(err, &ce) {
						t.Fatalf("%s level %d cut %d: unexpected error %v", name, level, cut, err)
					}
				}
			}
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

func TestWriterError(t *testing.T) {
	in := samples()["random"]
	for _, level := range []int{0, 6} {
		var buf bytes.Buffer
		fw, _ := flate.NewWriter(&buf, level)
		fw.Write(in)
		fw.Write(in)
		fw.Close()
		for after := 0; after < 2; after++ {
			_, err := Inflate(bitio.NewReader(bytes.NewReader(buf.Bytes())), &failWriter{after: after}, nil)
			if err == nil || err.Error() != "disk full" {
				t.Fatalf("level %d: want disk full, got %v", level, err)
			}
		}
	}
}

func TestBlockTypeName(t *testing.T) {
	for typ, want := range []string{"stored", "fixed", "dynamic", "reserved"} {
		if BlockTypeName(typ) != want {
			t.Fatalf("BlockTypeName(%d)", typ)
		}
	}
}

func FuzzInflate(f *testing.F) {
	for _, in := range samples() {
		if len(in) > 2000 {
			in = in[:2000]
		}
		for _, level := range []int{0, 1, 9} {
			var buf bytes.Buffer
			fw, _ := flate.NewWriter(&buf, level)
			fw.Write(in)
			fw.Close()
			f.Add(buf.Bytes())
		}
	}
	f.Add([]byte{0x05, 0xc0, 0x21, 0x01, 0x00})
	f.Fuzz(func(t *testing.T, data []byte) {
		var out countWriter
		n, err := Inflate(bitio.NewReader(bytes.NewReader(data)), &out, nil)
		if err == nil && n != out.n {
			t.Fatalf("count mismatch")
		}
		// Whatever we decode must agree with compress/flate.
		want, ferr := io.ReadAll(flate.NewReader(bytes.NewReader(data)))
		if err == nil && ferr == nil && int64(len(want)) != n {
			t.Fatalf("length %d, compress/flate %d", n, len(want))
		}
	})
}

type countWriter struct{ n int64 }

func (c *countWriter) Write(p []byte) (int, error) {
	c.n += int64(len(p))
	return len(p), nil
}

func BenchmarkInflateText(b *testing.B) {
	in := samples()["text"]
	var buf bytes.Buffer
	fw, _ := flate.NewWriter(&buf, 6)
	fw.Write(in)
	fw.Close()
	b.SetBytes(int64(len(in)))
	for i := 0; i < b.N; i++ {
		Inflate(bitio.NewReader(bytes.NewReader(buf.Bytes())), io.Discard, nil)
	}
}

func TestMain(m *testing.M) { os.Exit(m.Run()) }

func TestInvalidHuffmanCode(t *testing.T) {
	// A dynamic block whose distance code is empty, followed by a match:
	// the distance lookup must fail with a clean error.
	s := newStreamWriter()
	s.bits(0b101, 3)
	s.bits(258-257, 5) // HLIT 258: symbols 0..257
	s.bits(0, 5)       // HDIST 1
	s.bits(18-4, 4)    // HCLEN 18: up to symbol 1 in CodeLengthOrder
	clLens := make([]uint8, 19)
	clLens[0], clLens[1], clLens[2], clLens[18] = 2, 2, 2, 2
	for i := 0; i < 18; i++ {
		s.bits(int(clLens[CodeLengthOrder[i]]), 3)
	}
	cl := huffman.NewEncoder(clLens)
	s.sym(cl, 18)
	s.bits(97-11, 7)
	s.sym(cl, 1) // 'a' gets length 1
	s.sym(cl, 18)
	s.bits(127, 7)
	s.sym(cl, 18)
	s.bits(20-11, 7)
	s.sym(cl, 2) // 256
	s.sym(cl, 2) // 257
	s.sym(cl, 0) // the only distance length is 0
	lit := make([]uint8, 258)
	lit['a'], lit[256], lit[257] = 1, 2, 2
	le := huffman.NewEncoder(lit)
	s.sym(le, 'a')
	s.sym(le, 257)
	s.bits(0xff, 8)
	expectCorrupt(t, "emptydist", s.bytes(), "invalid Huffman code")
}
