package main

import (
	"bytes"
	"compress/gzip"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/corpus"
)

func tgz(t *testing.T, stdin []byte, args ...string) (string, string, int) {
	t.Helper()
	var out, errb bytes.Buffer
	code := run(args, bytes.NewReader(stdin), &out, &errb)
	return out.String(), errb.String(), code
}

func writeFile(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCompressDecompressFiles(t *testing.T) {
	dir := t.TempDir()
	in := corpus.Log(100000, 1)
	src := writeFile(t, dir, "access.txt", in)
	if _, e, code := tgz(t, nil, "compress", "-v", src); code != 0 || !strings.Contains(e, "access.txt.gz") {
		t.Fatalf("compress: %d %s", code, e)
	}
	if st, err := os.Stat(src + ".gz"); err != nil || st.Mode().Perm() != 0o644 {
		t.Fatalf("output mode: %v %v", st.Mode(), err)
	}
	gzData, _ := os.ReadFile(src + ".gz")
	r, err := gzip.NewReader(bytes.NewReader(gzData))
	if err != nil || r.Name != "access.txt" {
		t.Fatalf("compress/gzip header: %v", err)
	}
	if got, _ := io.ReadAll(r); !bytes.Equal(got, in) {
		t.Fatal("compress/gzip read different data")
	}
	// Refuses to overwrite without -f.
	if _, e, code := tgz(t, nil, "compress", src); code != 1 || !strings.Contains(e, "already exists") {
		t.Fatalf("overwrite: %d %s", code, e)
	}
	if _, _, code := tgz(t, nil, "compress", "-f", "-level", "9", src); code != 0 {
		t.Fatal("compress -f failed")
	}
	os.Remove(src)
	if _, e, code := tgz(t, nil, "decompress", src+".gz"); code != 0 {
		t.Fatalf("decompress: %s", e)
	}
	if got, _ := os.ReadFile(src); !bytes.Equal(got, in) {
		t.Fatal("decompressed file differs")
	}
	out := filepath.Join(dir, "custom.out")
	if _, _, code := tgz(t, nil, "decompress", "-o", out, src+".gz"); code != 0 {
		t.Fatal("decompress -o failed")
	}
	// .tgz becomes .tar.
	tgzPath := filepath.Join(dir, "a.tgz")
	os.Rename(src+".gz", tgzPath)
	if _, e, code := tgz(t, nil, "d", tgzPath); code != 0 {
		t.Fatalf("decompress .tgz: %s", e)
	}
	if _, err := os.Stat(filepath.Join(dir, "a.tar")); err != nil {
		t.Fatal(err)
	}
}

func TestStdinStdout(t *testing.T) {
	in := corpus.JSON(50000, 2)
	compressed, _, code := tgz(t, in, "compress", "-c", "-level", "1")
	if code != 0 {
		t.Fatal("compress -c failed")
	}
	plain, _, code := tgz(t, []byte(compressed), "decompress")
	if code != 0 || plain != string(in) {
		t.Fatal("stdin round trip failed")
	}
	plain, _, code = tgz(t, []byte(compressed), "decompress", "-c", "-")
	if code != 0 || plain != string(in) {
		t.Fatal("decompress -c - failed")
	}
	// No file and no -c also means stdout.
	c2, _, _ := tgz(t, in, "c", "-")
	if len(c2) == 0 {
		t.Fatal("compress - wrote nothing")
	}
}

func TestSystemGzipReadsCLIOutput(t *testing.T) {
	bin, err := exec.LookPath("gzip")
	if err != nil {
		t.Skip("gzip binary not found")
	}
	dir := t.TempDir()
	for _, f := range corpus.Standard() {
		src := writeFile(t, dir, f.Name, f.Data)
		if _, e, code := tgz(t, nil, "compress", src); code != 0 {
			t.Fatal(e)
		}
		got, err := exec.Command(bin, "-d", "-c", src+".gz").Output()
		if err != nil || !bytes.Equal(got, f.Data) {
			t.Fatalf("%s: gzip -d: %v", f.Name, err)
		}
		if err := exec.Command(bin, "-t", src+".gz").Run(); err != nil {
			t.Fatalf("%s: gzip -t: %v", f.Name, err)
		}
	}
}

func TestInspect(t *testing.T) {
	dir := t.TempDir()
	src := writeFile(t, dir, "prose.txt", corpus.Prose(200000, 3))
	tgz(t, nil, "compress", src)
	// Append a second member with a stored block.
	rnd, _, _ := tgz(t, corpus.Random(1000, 1), "compress", "-c")
	f, _ := os.OpenFile(src+".gz", os.O_APPEND|os.O_WRONLY, 0)
	f.WriteString(rnd)
	f.Close()

	out, e, code := tgz(t, nil, "inspect", src+".gz")
	if code != 0 {
		t.Fatalf("inspect: %s", e)
	}
	for _, want := range []string{"member 1 at byte 0", "member 2", `name     "prose.txt"`, "flags    FNAME",
		"os       3 (Unix)", "dynamic", "stored", "HLIT", "literal/length code", "distance code", "literals", "crc32"} {
		if !strings.Contains(out, want) {
			t.Fatalf("inspect output missing %q:\n%s", want, out)
		}
	}
	short, _, _ := tgz(t, nil, "inspect", "-lengths=false", "-max-blocks", "1", src+".gz")
	if strings.Contains(short, "literal/length code") || strings.Count(short, "  block ") != 2 {
		t.Fatalf("inspect flags ignored:\n%s", short)
	}
	// From stdin, with an empty-mtime fixed-block member.
	data, _ := os.ReadFile(src + ".gz")
	tiny, _, _ := tgz(t, []byte("hi"), "compress", "-c")
	out, _, code = tgz(t, append([]byte(tiny), data...), "inspect")
	if code != 0 || !strings.Contains(out, "mtime    0 (not set)") || !strings.Contains(out, "fixed") {
		t.Fatalf("inspect stdin:\n%s", out)
	}
}

func TestInspectHeaderVariants(t *testing.T) {
	var buf bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&buf, 9)
	zw.Comment, zw.Extra, zw.OS = "note", []byte{1, 2, 3, 4}, 42
	zw.Write([]byte("x"))
	zw.Close()
	out, _, code := tgz(t, buf.Bytes(), "inspect")
	if code != 0 || !strings.Contains(out, `comment  "note"`) || !strings.Contains(out, "extra    4 bytes") ||
		!strings.Contains(out, "(other)") || !strings.Contains(out, "FEXTRA FCOMMENT") {
		t.Fatalf("inspect:\n%s", out)
	}
	// A corrupt file still prints what was read, then fails.
	bad := buf.Bytes()[:len(buf.Bytes())-4]
	if _, _, code := tgz(t, bad, "inspect"); code != 1 {
		t.Fatal("truncated file should fail")
	}
}

func TestBench(t *testing.T) {
	dir := t.TempDir()
	writeFile(t, dir, "a.txt", corpus.Prose(20000, 1))
	writeFile(t, dir, "b.bin", corpus.Random(5000, 1))
	writeFile(t, dir, "skip.gz", []byte("ignored"))
	out, e, code := tgz(t, nil, "bench", "-levels", "1,9", "-min-time", "1ms", dir)
	if code != 0 {
		t.Fatalf("bench: %s", e)
	}
	for _, want := range []string{"level 1", "level 9", "tiny-gzip", "compress/gzip", "TOTAL", "a.txt", "b.bin"} {
		if !strings.Contains(out, want) {
			t.Fatalf("bench output missing %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "skip.gz") {
		t.Fatal(".gz files should be skipped")
	}
	if _, _, code := tgz(t, nil, "bench", "-levels", "0"); code != 2 {
		t.Fatal("bad level should be a usage error")
	}
	if _, _, code := tgz(t, nil, "bench", filepath.Join(dir, "missing")); code != 1 {
		t.Fatal("missing path should fail")
	}
}

func TestUsageAndErrors(t *testing.T) {
	if _, e, code := tgz(t, nil); code != 2 || !strings.Contains(e, "usage") {
		t.Fatal("no args")
	}
	if out, _, code := tgz(t, nil, "help"); code != 0 || !strings.Contains(out, "inspect") {
		t.Fatal("help")
	}
	if _, _, code := tgz(t, nil, "frobnicate"); code != 2 {
		t.Fatal("unknown command")
	}
	if _, _, code := tgz(t, nil, "compress", "-h"); code != 0 {
		t.Fatal("-h should exit 0")
	}
	if _, _, code := tgz(t, nil, "compress", "-nope"); code != 1 {
		t.Fatal("bad flag")
	}
	if _, _, code := tgz(t, nil, "compress", "a", "b"); code != 2 {
		t.Fatal("two files")
	}
	if _, _, code := tgz(t, nil, "compress", "/does/not/exist"); code != 1 {
		t.Fatal("missing file")
	}
	dir := t.TempDir()
	src := writeFile(t, dir, "plain.txt", []byte("not gzip"))
	if _, e, code := tgz(t, nil, "decompress", src); code != 2 || !strings.Contains(e, "unknown suffix") {
		t.Fatalf("unknown suffix: %d %s", code, e)
	}
	// A corrupt .gz leaves no output file behind.
	bad := writeFile(t, dir, "bad.gz", []byte{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 0xff})
	if _, _, code := tgz(t, nil, "decompress", bad); code != 1 {
		t.Fatal("corrupt input should fail")
	}
	if _, err := os.Stat(filepath.Join(dir, "bad")); !os.IsNotExist(err) {
		t.Fatal("partial output left behind")
	}
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if strings.HasPrefix(e.Name(), ".tgz-") {
			t.Fatal("temp file left behind")
		}
	}
	// Output directory that does not exist.
	if _, _, code := tgz(t, []byte("x"), "compress", "-o", filepath.Join(dir, "no", "such", "x.gz")); code != 1 {
		t.Fatal("bad output dir")
	}
	if _, _, code := tgz(t, nil, "decompress", "-bad"); code != 1 {
		t.Fatal("bad decompress flag")
	}
	if _, _, code := tgz(t, nil, "inspect", "-bad"); code != 1 {
		t.Fatal("bad inspect flag")
	}
	if _, _, code := tgz(t, nil, "inspect", "/does/not/exist"); code != 1 {
		t.Fatal("inspect missing file")
	}
	if _, _, code := tgz(t, nil, "decompress", "/does/not/exist.gz"); code != 1 {
		t.Fatal("decompress missing file")
	}
	if _, _, code := tgz(t, nil, "bench", "-bad"); code != 1 {
		t.Fatal("bad bench flag")
	}
}

func TestCompressReadError(t *testing.T) {
	dir := t.TempDir()
	// A directory opens fine but fails on read.
	if _, _, code := tgz(t, nil, "compress", "-o", filepath.Join(dir, "x.gz"), dir); code != 1 {
		t.Fatal("reading a directory should fail")
	}
	if _, _, code := tgz(t, nil, "compress", "-c", dir); code != 1 {
		t.Fatal("reading a directory should fail with -c")
	}
}
