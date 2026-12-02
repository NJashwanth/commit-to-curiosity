package bench

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/corpus"
)

func TestRunAndPrint(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "p.txt"), corpus.Prose(30000, 1), 0o644)
	os.WriteFile(filepath.Join(dir, "e.txt"), nil, 0o644)
	os.Mkdir(filepath.Join(dir, "sub"), 0o755)
	files, err := Files([]string{dir, filepath.Join(dir, "p.txt")})
	if err != nil || len(files) != 3 {
		t.Fatalf("Files: %v %v", files, err)
	}
	tools := DefaultTools()
	res, err := Run(files, []int{1, 6}, tools, time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 3*2*len(tools) {
		t.Fatalf("%d results", len(res))
	}
	tot := Totals(res)
	if len(tot) != 2*len(tools) || tot[0].Size != 60000 {
		t.Fatalf("totals %+v", tot)
	}
	var out bytes.Buffer
	Print(&out, res)
	s := out.String()
	if !strings.Contains(s, "level 6") || !strings.Contains(s, "TOTAL") || !strings.Contains(s, "%") {
		t.Fatal(s)
	}
	if (Result{}).Ratio() != 0 || mbps(1, 0) != 0 {
		t.Fatal("zero cases")
	}
}

func TestFilesErrors(t *testing.T) {
	if _, err := Files([]string{"/does/not/exist"}); err == nil {
		t.Fatal("missing path")
	}
	if _, err := Files([]string{t.TempDir()}); err == nil {
		t.Fatal("empty dir")
	}
	t.Run("unreadable", func(t *testing.T) {
		locked := filepath.Join(t.TempDir(), "locked")
		os.Mkdir(locked, 0o000)
		defer os.Chmod(locked, 0o755)
		if _, err := os.ReadDir(locked); err == nil {
			t.Skip("running as a user that can read mode-000 directories")
		}
		if _, err := Files([]string{locked}); err == nil {
			t.Fatal("unreadable dir")
		}
	})
}

type brokenTool struct {
	failComp, failDecomp, corrupt, failCross bool
	calls                                    int
}

func (b *brokenTool) Name() string { return "broken" }
func (b *brokenTool) Compress(in []byte, level int) ([]byte, error) {
	if b.failComp {
		return nil, errors.New("compress failed")
	}
	return TinyGzip{}.Compress(in, level)
}
func (b *brokenTool) Decompress(in []byte) ([]byte, error) {
	b.calls++
	switch {
	case b.failDecomp:
		return nil, errors.New("decompress failed")
	case b.corrupt:
		return []byte("wrong"), nil
	case b.failCross && b.calls > 1:
		return nil, errors.New("cannot read")
	}
	return TinyGzip{}.Decompress(in)
}

func TestRunErrors(t *testing.T) {
	f := filepath.Join(t.TempDir(), "x")
	os.WriteFile(f, []byte("hello hello hello"), 0o644)
	for _, b := range []*brokenTool{{failComp: true}, {failDecomp: true}, {corrupt: true}, {failCross: true}} {
		if _, err := Run([]string{f}, []int{6}, []Tool{TinyGzip{}, b}, 0); err == nil {
			t.Fatalf("%+v: want error", b)
		}
	}
	if _, err := Run([]string{"/does/not/exist"}, []int{6}, DefaultTools(), 0); err == nil {
		t.Fatal("missing file")
	}
	if _, err := (TinyGzip{}).Compress(nil, 0); err == nil {
		t.Fatal("bad level")
	}
	if _, err := (StdGzip{}).Compress(nil, 42); err == nil {
		t.Fatal("bad level")
	}
	if _, err := (StdGzip{}).Decompress([]byte("nope")); err == nil {
		t.Fatal("bad data")
	}
	if _, err := (SystemGzip{Path: "/does/not/exist"}).Decompress(nil); err == nil {
		t.Fatal("missing binary")
	}
}
