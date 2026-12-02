package gzipfmt

import (
	"bytes"
	"compress/gzip"
	"errors"
	"io"
	"os/exec"
	"runtime"
	"testing"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/inflate"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/corpus"
)

func gz(t testing.TB, in []byte, level int, hdr Header) []byte {
	t.Helper()
	var buf bytes.Buffer
	w, err := NewWriter(&buf, level)
	if err != nil {
		t.Fatal(err)
	}
	w.Header = hdr
	if _, err := w.Write(in); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func gunzip(t testing.TB, data []byte) ([]byte, []Member, error) {
	t.Helper()
	var out bytes.Buffer
	m, err := Decompress(bytes.NewReader(data), &out, nil)
	return out.Bytes(), m, err
}

func samples() map[string][]byte {
	m := map[string][]byte{"empty": {}, "one": {0}}
	for _, f := range corpus.Standard() {
		m[f.Name] = f.Data
	}
	return m
}

func TestOracleCompressGzipReadsOurs(t *testing.T) {
	for name, in := range samples() {
		for _, level := range []int{1, 6, 9} {
			data := gz(t, in, level, Header{Name: name, ModTime: time.Unix(1700000000, 0), OS: OSUnix})
			r, err := gzip.NewReader(bytes.NewReader(data))
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			got, err := io.ReadAll(r)
			if err != nil || !bytes.Equal(got, in) {
				t.Fatalf("%s level %d: compress/gzip: %v", name, level, err)
			}
			if r.Name != name || r.ModTime.Unix() != 1700000000 || r.OS != OSUnix {
				t.Fatalf("%s: header %+v", name, r.Header)
			}
		}
	}
}

func TestOracleWeReadCompressGzip(t *testing.T) {
	for name, in := range samples() {
		for _, level := range []int{gzip.HuffmanOnly, gzip.NoCompression, 1, 5, 9} {
			var buf bytes.Buffer
			zw, _ := gzip.NewWriterLevel(&buf, level)
			zw.Name, zw.Comment, zw.Extra = name, "a comment", []byte{'A', 'B', 2, 0, 'h', 'i'}
			zw.ModTime = time.Unix(1234567890, 0)
			zw.Write(in)
			zw.Close()
			got, members, err := gunzip(t, buf.Bytes())
			if err != nil || !bytes.Equal(got, in) {
				t.Fatalf("%s level %d: %v", name, level, err)
			}
			m := members[0]
			if m.Name != name || m.Comment != "a comment" || len(m.Extra) != 6 || m.ModTime.Unix() != 1234567890 {
				t.Fatalf("%s: header %+v", name, m.Header)
			}
		}
	}
}

func TestOracleSystemGzip(t *testing.T) {
	bin, err := exec.LookPath("gzip")
	if err != nil {
		t.Skip("gzip binary not found")
	}
	for name, in := range samples() {
		for _, level := range []int{1, 6, 9} {
			// gzip -d reads ours.
			cmd := exec.Command(bin, "-d", "-c")
			cmd.Stdin = bytes.NewReader(gz(t, in, level, Header{Name: name}))
			got, err := cmd.Output()
			if err != nil || !bytes.Equal(got, in) {
				t.Fatalf("%s level %d: gzip -d: %v", name, level, err)
			}
		}
		for _, lvl := range []string{"-1", "-9"} {
			// We read gzip's.
			cmd := exec.Command(bin, "-c", lvl)
			cmd.Stdin = bytes.NewReader(in)
			data, err := cmd.Output()
			if err != nil {
				t.Fatal(err)
			}
			got, _, err := gunzip(t, data)
			if err != nil || !bytes.Equal(got, in) {
				t.Fatalf("%s gzip %s: %v", name, lvl, err)
			}
		}
	}
}

func TestHeaderFieldsRoundTrip(t *testing.T) {
	hdr := Header{Name: "café.txt", Comment: "naïve", Extra: []byte{1, 2, 3}, ModTime: time.Unix(99, 0), OS: OSUnknown, Text: true, HCRC: true}
	data := gz(t, []byte("text"), 9, hdr)
	if data[8] != 2 {
		t.Fatalf("XFL for level 9 = %d", data[8])
	}
	got, members, err := gunzip(t, data)
	if err != nil || string(got) != "text" {
		t.Fatal(err)
	}
	m := members[0]
	if m.Name != hdr.Name || m.Comment != hdr.Comment || !bytes.Equal(m.Extra, hdr.Extra) || !m.Text || !m.HCRC || m.OS != OSUnknown || m.ModTime.Unix() != 99 {
		t.Fatalf("header %+v", m)
	}
	// compress/gzip checks the header CRC too.
	if r, err := gzip.NewReader(bytes.NewReader(data)); err != nil || r.Name != "café.txt" {
		t.Fatalf("compress/gzip: %v", err)
	}
	if d := gz(t, nil, 1, Header{}); d[8] != 4 || d[3] != 0 || d[9] != 0 {
		t.Fatalf("level 1 header % x", d[:10])
	}
	// A corrupted header CRC is caught.
	bad := append([]byte{}, data...)
	bad[12] ^= 0xff // inside the extra field
	if _, _, err := gunzip(t, bad); !errors.Is(err, ErrHeader) {
		t.Fatalf("want header CRC error, got %v", err)
	}
}

func TestMultiMember(t *testing.T) {
	a, b := corpus.Prose(50000, 1), corpus.Log(30000, 2)
	data := append(gz(t, a, 6, Header{Name: "a"}), gz(t, b, 1, Header{Name: "b"})...)
	data = append(data, gz(t, nil, 9, Header{})...)
	var blocks []int
	var out bytes.Buffer
	members, err := Decompress(bytes.NewReader(data), &out, func(m int, _ inflate.BlockInfo) { blocks = append(blocks, m) })
	if err != nil || !bytes.Equal(out.Bytes(), append(append([]byte{}, a...), b...)) {
		t.Fatalf("multi-member: %v", err)
	}
	if len(members) != 3 || members[1].Name != "b" || members[1].Size != int64(len(b)) || members[1].StartByte == 0 {
		t.Fatalf("members %+v", members)
	}
	if blocks[0] != 0 || blocks[len(blocks)-1] != 2 {
		t.Fatalf("block member indices %v", blocks)
	}
	// gzip -d and compress/gzip also concatenate members.
	r, _ := gzip.NewReader(bytes.NewReader(data))
	if got, _ := io.ReadAll(r); len(got) != len(a)+len(b) {
		t.Fatal("compress/gzip read different multi-member output")
	}
	if bin, err := exec.LookPath("gzip"); err == nil {
		cmd := exec.Command(bin, "-d", "-c")
		cmd.Stdin = bytes.NewReader(data)
		if got, err := cmd.Output(); err != nil || len(got) != len(a)+len(b) {
			t.Fatalf("gzip -d multi-member: %v", err)
		}
	}
}

func TestCorruptAndTruncated(t *testing.T) {
	in := corpus.Prose(20000, 3)
	data := gz(t, in, 6, Header{Name: "x"})
	cases := map[string]struct {
		data []byte
		want error
	}{
		"empty":      {nil, ErrHeader},
		"magic":      {append([]byte{0x1f, 0x8c}, data[2:]...), ErrHeader},
		"method":     {append([]byte{0x1f, 0x8b, 7}, data[3:]...), ErrHeader},
		"reserved":   {append([]byte{0x1f, 0x8b, 8, 0x80}, data[4:]...), ErrHeader},
		"shortHdr":   {data[:5], ErrHeader},
		"crc":        {flip(data, len(data)-6), ErrChecksum},
		"isize":      {flip(data, len(data)-2), ErrSize},
		"trailer":    {data[:len(data)-3], io.ErrUnexpectedEOF},
		"deflate":    {data[:len(data)/2], io.ErrUnexpectedEOF},
		"trailing":   {append(append([]byte{}, data...), 'j', 'u', 'n', 'k'), ErrTrailing},
		"secondHdr":  {append(append([]byte{}, data...), 0x1f), ErrHeader},
		"nameNoTerm": {data[:11], ErrHeader},
	}
	for name, c := range cases {
		if _, _, err := gunzip(t, c.data); !errors.Is(err, c.want) {
			t.Errorf("%s: want %v, got %v", name, c.want, err)
		}
	}
	// Every truncation point gives an error, never a panic or silent success.
	for cut := 0; cut < len(data); cut += 7 {
		if _, _, err := gunzip(t, data[:cut]); err == nil {
			t.Fatalf("cut %d: no error", cut)
		}
	}
}

func flip(b []byte, i int) []byte {
	c := append([]byte{}, b...)
	c[i] ^= 0x01
	return c
}

func TestWriterErrors(t *testing.T) {
	if _, err := NewWriter(io.Discard, 10); err == nil {
		t.Fatal("level 10 accepted")
	}
	w, _ := NewWriter(io.Discard, 6)
	w.Name = "bad€" // not Latin-1
	if _, err := w.Write([]byte("x")); err == nil {
		t.Fatal("non-Latin-1 name accepted")
	}
	w, _ = NewWriter(io.Discard, 6)
	w.Comment = "nul\x00"
	if err := w.Close(); err == nil {
		t.Fatal("NUL in comment accepted")
	}
	w, _ = NewWriter(io.Discard, 6)
	w.Extra = make([]byte, 70000)
	if err := w.Close(); err == nil {
		t.Fatal("oversized extra accepted")
	}
	w, _ = NewWriter(io.Discard, 6)
	w.Close()
	if err := w.Close(); err != nil {
		t.Fatal("second Close should be a no-op")
	}
	if _, err := w.Write([]byte("x")); !errors.Is(err, ErrClosed) {
		t.Fatalf("want ErrClosed, got %v", err)
	}
	if len(w.Blocks()) != 1 {
		t.Fatal("expected one block")
	}
	w, _ = NewWriter(errWriter{}, 6)
	if err := w.Close(); err == nil {
		t.Fatal("want header write error")
	}
	w, _ = NewWriter(&limitWriter{n: 1}, 6)
	if err := w.Close(); err == nil {
		t.Fatal("want deflate write error")
	}
	w, _ = NewWriter(&limitWriter{n: 2}, 6)
	if err := w.Close(); err == nil {
		t.Fatal("want trailer write error")
	}
	if (&Writer{}).Blocks() != nil {
		t.Fatal("Blocks before start")
	}
}

type errWriter struct{}

func (errWriter) Write([]byte) (int, error) { return 0, errors.New("nope") }

// limitWriter accepts n writes, then fails.
type limitWriter struct{ n int }

func (l *limitWriter) Write(p []byte) (int, error) {
	if l.n == 0 {
		return 0, errors.New("full")
	}
	l.n--
	return len(p), nil
}

func TestNewReader(t *testing.T) {
	in := corpus.JSON(100000, 1)
	r := NewReader(bytes.NewReader(gz(t, in, 6, Header{})))
	got, err := io.ReadAll(r)
	r.Close()
	if err != nil || !bytes.Equal(got, in) {
		t.Fatalf("NewReader: %v", err)
	}
}

type badReader struct{}

func (badReader) Read([]byte) (int, error) { return 0, errors.New("io error") }

func TestReadError(t *testing.T) {
	if _, err := Decompress(badReader{}, io.Discard, nil); err == nil || errors.Is(err, ErrHeader) {
		t.Fatalf("want io error, got %v", err)
	}
}

// TestLarge100MBBoundedMemory streams 100 MB through the compressor and
// back through the decompressor without holding either side in memory, and
// checks that the heap does not grow with the input.
func TestLarge100MBBoundedMemory(t *testing.T) {
	if testing.Short() {
		t.Skip("slow")
	}
	const size = 100 << 20
	pr, pw := io.Pipe()
	go func() {
		w, _ := NewWriter(pw, 1)
		_, err := io.Copy(w, corpus.NewReader(size))
		if err == nil {
			err = w.Close()
		}
		pw.CloseWithError(err)
	}()
	var peak uint64
	done := make(chan struct{})
	go func() {
		var ms runtime.MemStats
		for {
			select {
			case <-done:
				return
			case <-time.After(50 * time.Millisecond):
				runtime.ReadMemStats(&ms)
				if ms.HeapInuse > peak {
					peak = ms.HeapInuse
				}
			}
		}
	}()
	cw := &countWriter{}
	members, err := Decompress(pr, cw, nil)
	close(done)
	if err != nil {
		t.Fatal(err)
	}
	if cw.n != size || members[0].Size != size {
		t.Fatalf("decoded %d bytes", cw.n)
	}
	if peak > 64<<20 {
		t.Fatalf("heap peaked at %d MB for a 100 MB stream", peak>>20)
	}
	t.Logf("100 MB round trip, heap peak %.1f MB, compressed %d bytes", float64(peak)/(1<<20), members[0].DataBits/8)
}

type countWriter struct{ n int64 }

func (c *countWriter) Write(p []byte) (int, error) {
	c.n += int64(len(p))
	return len(p), nil
}
