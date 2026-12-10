package lsm

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"testing"

	"tinylsm/vfs"
)

func TestCrashRecoverySync(t *testing.T) {
	torn, mid := 0, 0
	for seed := uint64(1); seed <= 150; seed++ {
		r := RunCrash(seed, 400, true)
		if r.Err != nil {
			t.Fatalf("seed %d: %v", seed, r.Err)
		}
		if r.Recovered < r.Completed {
			t.Fatalf("seed %d: lost an acknowledged write", seed)
		}
		if r.Recovery.TornTail {
			torn++
		}
		if r.Recovered > r.Completed {
			mid++ // the write in flight made it
		}
	}
	if torn == 0 {
		t.Fatal("no trial ever cut a log record in half")
	}
	t.Logf("torn tails %d, in-flight writes kept %d", torn, mid)
}

func TestCrashRecoveryNoSyncKeepsAPrefix(t *testing.T) {
	lost := 0
	for seed := uint64(1000); seed <= 1150; seed++ {
		r := RunCrash(seed, 400, false)
		if r.Err != nil {
			t.Fatalf("seed %d: %v", seed, r.Err)
		}
		if r.Recovered < r.Completed {
			lost++
		}
	}
	if lost == 0 {
		t.Fatal("without sync some trial should lose its unsynced tail")
	}
}

// Every write error surfaces, sticks, and a reopen recovers what was
// durable.
func TestInjectedFailures(t *testing.T) {
	for failAt := int64(5); failAt < 400; failAt += 13 {
		fs := vfs.NewMem()
		opts := CrashOptions(fs, true)
		db, err := Open("", opts)
		if err != nil {
			t.Fatal(err)
		}
		fs.FailAt = fs.Ops() + failAt
		var werr error
		acked := 0
		for i := 0; i < 300 && werr == nil; i++ {
			if werr = db.Put([]byte(fmt.Sprintf("k%03d", i%97)), []byte(fmt.Sprint(i))); werr == nil {
				acked++
			}
		}
		if werr == nil {
			werr = db.CompactAll()
		}
		if !errors.Is(werr, vfs.ErrInjected) {
			t.Fatalf("failAt %d: %v", failAt, werr)
		}
		if err := db.Put([]byte("x"), nil); err == nil && db.err != nil {
			t.Fatal("error not sticky")
		}
		db.Close()
		fs.FailAt = 0
		db2, err := Open("", opts)
		if err != nil {
			t.Fatalf("failAt %d: reopen: %v", failAt, err)
		}
		// Every acknowledged write is there; the write that failed may or
		// may not be, since it can fail after reaching the log.
		for i := max(0, acked-97); i < acked; i++ {
			v, err := db2.Get([]byte(fmt.Sprintf("k%03d", i%97)))
			if err != nil || (string(v) != fmt.Sprint(i) && string(v) != fmt.Sprint(acked)) {
				t.Fatalf("failAt %d: write %d lost (%q %v)", failAt, i, v, err)
			}
		}
		db2.Close()
	}
}

func TestOpenErrors(t *testing.T) {
	fs := vfs.NewMem()
	w, _ := fs.Create("CURRENT")
	w.Write([]byte("garbage\n"))
	if _, err := Open("", &Options{FS: fs}); err == nil {
		t.Fatal("bad CURRENT accepted")
	}
	w, _ = fs.Create("CURRENT")
	w.Write([]byte("MANIFEST-000009\n"))
	if _, err := Open("", &Options{FS: fs}); err == nil {
		t.Fatal("missing manifest accepted")
	}
	// A manifest with a corrupt record in the middle is refused.
	fs = vfs.NewMem()
	db, _ := Open("", CrashOptions(fs, true))
	for i := 0; i < 300; i++ {
		db.Put([]byte(fmt.Sprintf("k%03d", i)), make([]byte, 40))
	}
	db.Close()
	names, _ := fs.List()
	for _, n := range names {
		if k, _ := parseName(n); k == kindManifest {
			r, _ := fs.Open(n)
			data := make([]byte, r.Size())
			r.ReadAt(data, 0)
			data[10] ^= 0xff
			w, _ := fs.Create(n)
			w.Write(data)
			w.Write([]byte("tail that is not zeros"))
		}
	}
	if _, err := Open("", CrashOptions(fs, true)); err == nil {
		t.Fatal("corrupt manifest accepted")
	}
	// A corrupt log record in the middle is refused too.
	fs = vfs.NewMem()
	db, _ = Open("", &Options{FS: fs})
	for i := 0; i < 10; i++ {
		db.Put([]byte(fmt.Sprintf("k%03d", i)), make([]byte, 40))
	}
	db.Close()
	names, _ = fs.List()
	for _, n := range names {
		if k, _ := parseName(n); k == kindLog {
			r, _ := fs.Open(n)
			data := make([]byte, r.Size())
			r.ReadAt(data, 0)
			if len(data) > 20 {
				data[12] ^= 0xff
				w, _ := fs.Create(n)
				w.Write(data)
			}
		}
	}
	if _, err := Open("", &Options{FS: fs}); err == nil {
		t.Fatal("corrupt log accepted")
	}
	// A corrupt table shows up as an error from Get.
	fs = vfs.NewMem()
	db, _ = Open("", &Options{FS: fs})
	db.Put([]byte("k"), []byte("v"))
	db.Flush()
	db.Close()
	names, _ = fs.List()
	for _, n := range names {
		if k, _ := parseName(n); k == kindTable {
			w, _ := fs.Create(n)
			w.Write([]byte("not a table"))
		}
	}
	db, err := Open("", &Options{FS: fs})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Get([]byte("k")); err == nil {
		t.Fatal("corrupt table read")
	}
	it := db.NewIter(nil)
	it.First()
	if it.Valid() || it.Err() == nil {
		t.Fatal("iterator over corrupt table")
	}
	it.Close()
	db.Close()
}

func TestCrashImageIsDeterministic(t *testing.T) {
	a, b := RunCrash(42, 200, true), RunCrash(42, 200, true)
	if a.CrashAt != b.CrashAt || a.Recovered != b.Recovered || a.FSOps != b.FSOps {
		t.Fatal("same seed, different run")
	}
	_ = rand.New(rand.NewPCG(1, 1))
}
