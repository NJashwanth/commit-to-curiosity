package vfs

import (
	"errors"
	"io"
	"math/rand/v2"
	"testing"
)

func exercise(t *testing.T, fs FS) {
	t.Helper()
	w, err := fs.Create("a")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("hello world")); err != nil {
		t.Fatal(err)
	}
	if err := w.Sync(); err != nil {
		t.Fatal(err)
	}
	w.Close()
	r, err := fs.Open("a")
	if err != nil {
		t.Fatal(err)
	}
	if r.Size() != 11 {
		t.Fatal("size", r.Size())
	}
	buf := make([]byte, 5)
	if n, err := r.ReadAt(buf, 6); n != 5 || (err != nil && err != io.EOF) || string(buf) != "world" {
		t.Fatal("readat", n, err, string(buf))
	}
	if _, err := r.ReadAt(buf, 9); err != io.EOF {
		t.Fatal("short read should be EOF", err)
	}
	r.Close()
	if err := fs.Rename("a", "b"); err != nil {
		t.Fatal(err)
	}
	names, _ := fs.List()
	if len(names) != 1 || names[0] != "b" {
		t.Fatal(names)
	}
	if _, err := fs.Open("a"); !IsNotExist(err) {
		t.Fatal("open missing", err)
	}
	if err := fs.Rename("a", "c"); err == nil {
		t.Fatal("rename missing")
	}
	if err := fs.Remove("b"); err != nil {
		t.Fatal(err)
	}
	if err := fs.Remove("b"); !IsNotExist(err) {
		t.Fatal("remove missing", err)
	}
}

func TestOSFS(t *testing.T) {
	fs, err := OS(t.TempDir() + "/sub")
	if err != nil {
		t.Fatal(err)
	}
	exercise(t, fs)
	if _, err := OS("/proc/self/nope/x"); err == nil {
		t.Fatal("expected mkdir error")
	}
}

func TestMemFS(t *testing.T) {
	fs := NewMem()
	exercise(t, fs)
	if fs.Ops() == 0 {
		t.Fatal("ops")
	}
	w, _ := fs.Create("x")
	w.Close()
	if _, err := w.Write([]byte("z")); err == nil {
		t.Fatal("write after close")
	}
	if err := w.Sync(); err == nil {
		t.Fatal("sync after close")
	}
}

func TestCrashKeepsSyncedAndPrefixOfUnsynced(t *testing.T) {
	fs := NewMem()
	w, _ := fs.Create("f")
	w.Write([]byte("durable"))
	w.Sync()
	w.Write([]byte("-maybe-lost"))
	sawShort, sawZeros := false, false
	for seed := uint64(0); seed < 200; seed++ {
		img := fs.Crash(rand.New(rand.NewPCG(seed, 1)))
		r, _ := img.Open("f")
		data := make([]byte, r.Size())
		r.ReadAt(data, 0)
		if len(data) < 7 || string(data[:7]) != "durable" {
			t.Fatal("lost synced data")
		}
		full := "durable-maybe-lost"
		i := 7
		for ; i < len(data) && i < len(full) && data[i] == full[i]; i++ {
		}
		for j := i; j < len(data); j++ {
			if data[j] != 0 {
				t.Fatalf("unexpected byte %q in %q", data[j], data)
			}
			sawZeros = true
		}
		if len(data) < len(full) {
			sawShort = true
		}
	}
	if !sawShort || !sawZeros {
		t.Fatal("crash images not varied")
	}
	if img := fs.Crash(nil); img.Size() != 7 {
		t.Fatal("nil rng keeps exactly the synced bytes")
	}
}

func TestCrashPointAndFailures(t *testing.T) {
	fs := NewMem()
	fs.SetCrashPoint(2, rand.New(rand.NewPCG(1, 1)))
	w, _ := fs.Create("f") // op 1
	w.Write([]byte("a"))   // op 2: image taken here
	if fs.CrashImage() == nil {
		t.Fatal("no image")
	}
	w.Sync()
	if names, _ := fs.CrashImage().List(); len(names) != 1 {
		t.Fatal(names)
	}
	fs.FailAt = fs.Ops() + 1
	if _, err := fs.Create("g"); !errors.Is(err, ErrInjected) {
		t.Fatal(err)
	}
	fs.FailAt = fs.Ops() + 1
	if _, err := w.Write([]byte("b")); !errors.Is(err, ErrInjected) {
		t.Fatal(err)
	}
	fs.FailAt = fs.Ops() + 1
	if err := w.Sync(); !errors.Is(err, ErrInjected) {
		t.Fatal(err)
	}
	fs.FailAt = fs.Ops() + 1
	if err := fs.Rename("f", "h"); !errors.Is(err, ErrInjected) {
		t.Fatal(err)
	}
	fs.FailAt = fs.Ops() + 1
	if err := fs.Remove("f"); !errors.Is(err, ErrInjected) {
		t.Fatal(err)
	}
}
