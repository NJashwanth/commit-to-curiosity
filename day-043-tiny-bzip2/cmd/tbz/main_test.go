package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func call(t *testing.T, stdin []byte, args ...string) (int, string, string) {
	t.Helper()
	var out, errb bytes.Buffer
	code := run(args, bytes.NewReader(stdin), &out, &errb)
	return code, out.String(), errb.String()
}

func sampleData() []byte {
	var b bytes.Buffer
	for i := 0; i < 30000; i++ {
		b.WriteString("line ")
		b.WriteString(strings.Repeat("x", i%7))
		b.WriteString("\n")
	}
	return b.Bytes()
}

func TestCompressDecompressFiles(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "a.txt")
	data := sampleData()
	os.WriteFile(in, data, 0o644)
	if code, _, e := call(t, nil, "c", "-1", "-j", "2", in); code != 0 {
		t.Fatal(e)
	}
	comp, err := os.ReadFile(in + ".bz2")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath("bzip2"); err == nil {
		cmd := exec.Command("bzip2", "-c", "-1", in)
		want, _ := cmd.Output()
		if !bytes.Equal(comp, want) {
			t.Fatal("not identical to bzip2 -1")
		}
	}
	os.Remove(in)
	if code, _, e := call(t, nil, "d", in+".bz2"); code != 0 {
		t.Fatal(e)
	}
	back, _ := os.ReadFile(in)
	if !bytes.Equal(back, data) {
		t.Fatal("round trip")
	}
	// Explicit output and a name without .bz2.
	other := filepath.Join(dir, "packed")
	os.WriteFile(other, comp, 0o644)
	if code, _, e := call(t, nil, "d", other); code != 0 {
		t.Fatal(e)
	}
	if b, _ := os.ReadFile(other + ".out"); !bytes.Equal(b, data) {
		t.Fatal(".out")
	}
	if code, _, _ := call(t, nil, "c", "-random", "-o", filepath.Join(dir, "r.bz2"), in); code != 0 {
		t.Fatal("random")
	}
	code, out, _ := call(t, nil, "explain", filepath.Join(dir, "r.bz2"))
	if code != 0 || !strings.Contains(out, "randomised") {
		t.Fatal(out)
	}
}

func TestStdinStdout(t *testing.T) {
	data := sampleData()
	code, comp, _ := call(t, data, "c", "-")
	if code != 0 {
		t.Fatal("c -")
	}
	code, back, _ := call(t, []byte(comp), "d", "-")
	if code != 0 || back != string(data) {
		t.Fatal("d -")
	}
}

func TestInspectionCommands(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "a.txt")
	data := bytes.Repeat(sampleData(), 5)
	os.WriteFile(in, data, 0o644)
	call(t, nil, "c", "-1", in)
	bzf := in + ".bz2"

	code, out, _ := call(t, nil, "t", bzf)
	if code != 0 || !strings.Contains(out, "ok") {
		t.Fatal(out)
	}
	code, out, _ = call(t, nil, "explain", bzf)
	if code != 0 || !strings.Contains(out, "blocks") || strings.Count(out, "\n") < 4 {
		t.Fatal(out)
	}
	code, out, _ = call(t, nil, "stages", "-1", in)
	if code != 0 || !strings.Contains(out, "order-0") {
		t.Fatal(out)
	}
	// Damage block 1 and recover the rest.
	comp, _ := os.ReadFile(bzf)
	comp[len(comp)/2] ^= 0xFF
	bad := filepath.Join(dir, "bad.bz2")
	os.WriteFile(bad, comp, 0o644)
	code, out, _ = call(t, nil, "t", bad)
	if code == 0 || !strings.Contains(out, "bzip2:") {
		t.Fatal("t on a bad file")
	}
	rec := filepath.Join(dir, "rec")
	code, out, _ = call(t, nil, "recover", "-o", rec, bad)
	if code != 0 || !strings.Contains(out, "LOST") || !strings.Contains(out, "blocks recovered") {
		t.Fatal(out)
	}
	if b, _ := os.ReadFile(rec); len(b) == 0 || len(b) >= len(data) {
		t.Fatalf("recovered %d", len(b))
	}
}

func TestOracleAndBench(t *testing.T) {
	if _, err := exec.LookPath("bzip2"); err != nil {
		t.Skip("no bzip2")
	}
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "a"), sampleData(), 0o644)
	os.WriteFile(filepath.Join(dir, "b"), []byte("hello hello hello"), 0o644)
	code, out, e := call(t, nil, "oracle", "-levels", "1,9", dir)
	if code != 0 || !strings.Contains(out, "4 of 4 compressions identical") {
		t.Fatal(out, e)
	}
	code, out, _ = call(t, nil, "bench", "-reps", "1", "-j", "2", filepath.Join(dir, "a"))
	if code != 0 || !strings.Contains(out, "tbz-c-j2") {
		t.Fatal(out)
	}
}

func TestErrors(t *testing.T) {
	cases := [][]string{
		{},
		{"nope"},
		{"c"},
		{"c", "/does/not/exist"},
		{"c", "-bogus", "x"},
		{"d"},
		{"d", "/does/not/exist"},
		{"t"},
		{"explain"},
		{"explain", "/does/not/exist"},
		{"stages"},
		{"recover"},
		{"oracle", "-levels", "0"},
		{"oracle", "/does/not/exist"},
		{"bench"},
		{"d", "-bogus"},
	}
	for _, c := range cases {
		if code, _, _ := call(t, nil, c...); code == 0 {
			t.Fatalf("%v should fail", c)
		}
	}
	if code, _, _ := call(t, []byte("not bzip2"), "d", "-"); code == 0 {
		t.Fatal("garbage input")
	}
}
