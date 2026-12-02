package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestRunMatchesCommittedTestdata(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	if err := run(dir, &out); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*"))
	if len(files) != 7 {
		t.Fatalf("wrote %d files", len(files))
	}
	for _, f := range files {
		got, _ := os.ReadFile(f)
		want, err := os.ReadFile(filepath.Join("..", "..", "..", "testdata", filepath.Base(f)))
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s differs from testdata/", filepath.Base(f))
		}
	}
	if err := run(filepath.Join(dir, "prose.txt", "sub"), &out); err == nil {
		t.Fatal("want error for a path under a file")
	}
	blocked := filepath.Join(dir, "blocked")
	os.MkdirAll(filepath.Join(blocked, "prose.txt"), 0o755)
	if err := run(blocked, &out); err == nil {
		t.Fatal("want error writing over a directory")
	}
}
