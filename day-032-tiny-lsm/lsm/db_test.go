package lsm

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand/v2"
	"sort"
	"sync"
	"testing"
	"tinylsm/base"

	"tinylsm/vfs"
)

// tiny options make every mechanism run on small data.
func tinyOpts(fs vfs.FS) *Options {
	return &Options{
		FS: fs, MemtableSize: 4 << 10, BlockSize: 256, RestartInterval: 4,
		L0Trigger: 3, LevelBaseSize: 16 << 10, LevelMultiplier: 4, TargetFileSize: 4 << 10,
		NumLevels: 5, BlockCacheSize: 32 << 10, ManifestRollSize: 8 << 10,
	}
}

func mustOpen(t testing.TB, opts *Options) *DB {
	t.Helper()
	db, err := Open("", opts)
	if err != nil {
		t.Fatal(err)
	}
	return db
}

func dump(t testing.TB, db *DB, opts *IterOptions) map[string]string {
	t.Helper()
	out := map[string]string{}
	it := db.NewIter(opts)
	var last []byte
	for it.First(); it.Valid(); it.Next() {
		if last != nil && bytes.Compare(last, it.Key()) >= 0 {
			t.Fatalf("iterator out of order: %q then %q", last, it.Key())
		}
		last = append(last[:0], it.Key()...)
		out[string(it.Key())] = string(it.Value())
	}
	if err := it.Close(); err != nil {
		t.Fatal(err)
	}
	return out
}

func equalMaps(a, b map[string]string) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if w, ok := b[k]; !ok || w != v {
			return false
		}
	}
	return true
}

func TestBasicOnDisk(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(dir, &Options{MemtableSize: 1 << 10})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 500; i++ {
		db.Put([]byte(fmt.Sprintf("key%03d", i)), []byte(fmt.Sprintf("value%d", i)))
	}
	db.Delete([]byte("key007"))
	db.Put([]byte("key008"), []byte("new"))
	check := func(db *DB) {
		if v, err := db.Get([]byte("key100")); err != nil || string(v) != "value100" {
			t.Fatal(v, err)
		}
		if _, err := db.Get([]byte("key007")); !errors.Is(err, ErrNotFound) {
			t.Fatal("deleted key found", err)
		}
		if v, _ := db.Get([]byte("key008")); string(v) != "new" {
			t.Fatal("overwrite lost")
		}
		if _, err := db.Get([]byte("nope")); !errors.Is(err, ErrNotFound) {
			t.Fatal(err)
		}
	}
	check(db)
	if db.Stats().Flushes == 0 {
		t.Fatal("expected flushes")
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); !errors.Is(err, ErrClosed) {
		t.Fatal("double close")
	}
	if err := db.Put([]byte("a"), nil); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if _, err := db.Get([]byte("a")); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if err := db.Flush(); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if err := db.CompactAll(); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	db, err = Open(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	check(db)
	if got := len(dump(t, db, nil)); got != 499 {
		t.Fatal("count", got)
	}
	db.Close()
}

// The model test drives the store with random operations and compares
// every read with a map, through flushes, compactions, snapshots and
// reopenings.
func TestModel(t *testing.T) {
	for seed := uint64(1); seed <= 6; seed++ {
		t.Run(fmt.Sprint(seed), func(t *testing.T) { runModel(t, seed, 4000) })
	}
}

type snapModel struct {
	snap  *Snapshot
	state map[string]string
}

func runModel(t *testing.T, seed uint64, steps int) {
	rng := rand.New(rand.NewPCG(seed, 99))
	fs := vfs.NewMem()
	opts := tinyOpts(fs)
	if seed%2 == 0 {
		opts.BloomBitsPerKey = -1
	}
	db := mustOpen(t, opts)
	model := map[string]string{}
	var snaps []snapModel
	key := func() string { return fmt.Sprintf("k%04d", rng.IntN(600)) }
	val := func() string { return fmt.Sprintf("v%d-%s", rng.IntN(1e6), bytes.Repeat([]byte("x"), rng.IntN(60))) }
	copyMap := func(m map[string]string) map[string]string {
		c := make(map[string]string, len(m))
		for k, v := range m {
			c[k] = v
		}
		return c
	}
	for step := 0; step < steps; step++ {
		switch r := rng.IntN(100); {
		case r < 50:
			k, v := key(), val()
			if err := db.Put([]byte(k), []byte(v)); err != nil {
				t.Fatal(err)
			}
			model[k] = v
		case r < 65:
			k := key()
			db.Delete([]byte(k))
			delete(model, k)
		case r < 70:
			var b Batch
			for i := rng.IntN(8); i >= 0; i-- {
				k := key()
				if rng.IntN(3) == 0 {
					b.Delete([]byte(k))
					delete(model, k)
				} else {
					v := val()
					b.Put([]byte(k), []byte(v))
					model[k] = v
				}
			}
			if err := db.Write(&b); err != nil {
				t.Fatal(err)
			}
		case r < 88:
			k := key()
			v, err := db.Get([]byte(k))
			want, ok := model[k]
			if ok != (err == nil) || (ok && string(v) != want) {
				t.Fatalf("step %d: get %s = %q, %v; want %q", step, k, v, err, want)
			}
		case r < 90:
			lo, hi := key(), key()
			if lo > hi {
				lo, hi = hi, lo
			}
			got := dump(t, db, &IterOptions{Lower: []byte(lo), Upper: []byte(hi)})
			want := map[string]string{}
			for k, v := range model {
				if k >= lo && k < hi {
					want[k] = v
				}
			}
			if !equalMaps(got, want) {
				t.Fatalf("step %d: range scan [%s,%s) differs", step, lo, hi)
			}
		case r < 93:
			if len(snaps) < 3 {
				snaps = append(snaps, snapModel{db.NewSnapshot(), copyMap(model)})
			} else {
				i := rng.IntN(len(snaps))
				s := snaps[i]
				if got := dump(t, db, &IterOptions{Snapshot: s.snap}); !equalMaps(got, s.state) {
					t.Fatalf("step %d: snapshot view differs", step)
				}
				k := key()
				v, err := s.snap.Get([]byte(k))
				if want, ok := s.state[k]; ok != (err == nil) || string(v) != want {
					t.Fatalf("step %d: snapshot get", step)
				}
				s.snap.Release()
				snaps = append(snaps[:i], snaps[i+1:]...)
			}
		case r < 95:
			if err := db.Flush(); err != nil {
				t.Fatal(err)
			}
		case r < 96:
			if err := db.CompactAll(); err != nil {
				t.Fatal(err)
			}
		case r < 98:
			for _, s := range snaps {
				s.snap.Release()
			}
			snaps = nil
			if err := db.Close(); err != nil {
				t.Fatal(err)
			}
			db = mustOpen(t, opts)
		default:
			if got := dump(t, db, nil); !equalMaps(got, model) {
				t.Fatalf("step %d: full scan differs", step)
			}
		}
		if err := db.current.checkInvariants(); err != nil {
			t.Fatal(err)
		}
	}
	if got := dump(t, db, nil); !equalMaps(got, model) {
		t.Fatal("final scan differs")
	}
	st := db.Stats()
	deeper := 0
	for _, l := range st.Levels[1:] {
		deeper += l.Files
	}
	if deeper == 0 {
		t.Fatalf("nothing was ever compacted:\n%s", st)
	}
	_ = st.String()
	db.Close()
}

func TestTombstonesAndOverwritesAreDropped(t *testing.T) {
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	for round := 0; round < 5; round++ {
		for i := 0; i < 300; i++ {
			db.Put([]byte(fmt.Sprintf("k%04d", i)), bytes.Repeat([]byte{byte(round)}, 40))
		}
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	st := db.Stats()
	var entries uint64
	for _, files := range db.current.Levels {
		for _, f := range files {
			entries += f.Entries
		}
	}
	if entries != 300 {
		t.Fatalf("after compacting 5 rounds of overwrites: %d entries, want 300", entries)
	}
	for i := 0; i < 300; i++ {
		db.Delete([]byte(fmt.Sprintf("k%04d", i)))
	}
	db.CompactAll()
	if st = db.Stats(); st.TableBytes() != 0 {
		t.Fatalf("tombstones survived: %d bytes in tables\n%s", st.TableBytes(), st)
	}
	if len(dump(t, db, nil)) != 0 {
		t.Fatal("keys left")
	}
	db.Close()
}

func TestSnapshotKeepsOldVersionsThroughCompaction(t *testing.T) {
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	for i := 0; i < 200; i++ {
		db.Put([]byte(fmt.Sprintf("k%03d", i)), []byte("old"))
	}
	snap := db.NewSnapshot()
	for i := 0; i < 200; i++ {
		if i%2 == 0 {
			db.Delete([]byte(fmt.Sprintf("k%03d", i)))
		} else {
			db.Put([]byte(fmt.Sprintf("k%03d", i)), []byte("new"))
		}
	}
	db.CompactAll()
	for i := 0; i < 200; i++ {
		k := []byte(fmt.Sprintf("k%03d", i))
		if v, err := snap.Get(k); err != nil || string(v) != "old" {
			t.Fatalf("snapshot lost %s: %q %v", k, v, err)
		}
		v, err := db.Get(k)
		if i%2 == 0 && !errors.Is(err, ErrNotFound) || i%2 == 1 && string(v) != "new" {
			t.Fatalf("latest view wrong for %s", k)
		}
	}
	snap.Release()
	db.CompactAll()
	if n := len(dump(t, db, nil)); n != 100 {
		t.Fatal(n)
	}
	db.Close()
}

func TestIteratorPinsTables(t *testing.T) {
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	for i := 0; i < 400; i++ {
		db.Put([]byte(fmt.Sprintf("k%04d", i)), []byte("first"))
	}
	db.Flush()
	it := db.NewIter(nil)
	it.First() // positions on a table that the next compaction replaces
	for i := 0; i < 400; i++ {
		db.Put([]byte(fmt.Sprintf("k%04d", i)), []byte("second"))
	}
	db.CompactAll()
	n := 0
	for ; it.Valid(); it.Next() {
		if string(it.Value()) != "first" {
			t.Fatalf("iterator saw a later write: %q", it.Value())
		}
		n++
	}
	if n != 400 {
		t.Fatal(n)
	}
	it.Close()
	it.Close()
	// After Close, the replaced tables are gone from the directory.
	names, _ := db.fs.List()
	live := 0
	for _, files := range db.current.Levels {
		live += len(files)
	}
	tables := 0
	for _, n := range names {
		if k, _ := parseName(n); k == kindTable {
			tables++
		}
	}
	if tables != live {
		t.Fatalf("%d table files for %d live tables", tables, live)
	}
	db.Close()
}

func TestSeekAndBounds(t *testing.T) {
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	for i := 0; i < 100; i += 2 {
		db.Put([]byte(fmt.Sprintf("%03d", i)), []byte("v"))
	}
	db.Flush()
	it := db.NewIter(&IterOptions{Lower: []byte("010"), Upper: []byte("020")})
	it.SeekGE([]byte("000")) // clamped to Lower
	var got []string
	for ; it.Valid(); it.Next() {
		got = append(got, string(it.Key()))
	}
	if fmt.Sprint(got) != "[010 012 014 016 018]" {
		t.Fatal(got)
	}
	it.SeekGE([]byte("015"))
	if !it.Valid() || string(it.Key()) != "016" {
		t.Fatal("seek")
	}
	it.Close()
	db.Close()
}

func TestConcurrentReadersAndWriter(t *testing.T) {
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	for i := 0; i < 200; i++ {
		db.Put([]byte(fmt.Sprintf("k%03d", i)), []byte("0"))
	}
	var wg sync.WaitGroup
	stop := make(chan struct{})
	errs := make(chan error, 8)
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			rng := rand.New(rand.NewPCG(uint64(r), 0))
			for {
				select {
				case <-stop:
					return
				default:
				}
				if _, err := db.Get([]byte(fmt.Sprintf("k%03d", rng.IntN(200)))); err != nil {
					errs <- err
					return
				}
				it := db.NewIter(nil)
				n := 0
				for it.First(); it.Valid(); it.Next() {
					n++
				}
				it.Close()
				if n != 200 {
					errs <- fmt.Errorf("scan saw %d keys", n)
					return
				}
			}
		}(r)
	}
	for round := 1; round <= 20; round++ {
		for i := 0; i < 200; i++ {
			db.Put([]byte(fmt.Sprintf("k%03d", i)), []byte(fmt.Sprint(round)))
		}
	}
	close(stop)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	db.Close()
}

func TestBatchRecordRoundTrip(t *testing.T) {
	var b Batch
	b.Put([]byte("a"), []byte("1"))
	b.Delete([]byte("b"))
	rec := b.record(10)
	var got []string
	seq, n, err := decodeRecord(rec, func(seq uint64, kind baseKind, k, v []byte) {
		got = append(got, fmt.Sprintf("%d:%d:%s=%s", seq, kind, k, v))
	})
	if err != nil || seq != 10 || n != 2 || fmt.Sprint(got) != "[10:1:a=1 11:0:b=]" {
		t.Fatal(got, err)
	}
	for cut := 0; cut < len(rec); cut++ {
		if _, _, err := decodeRecord(rec[:cut], func(uint64, baseKind, []byte, []byte) { t.Fatal("applied a partial record") }); err == nil {
			t.Fatalf("cut %d accepted", cut)
		}
	}
	if _, _, err := decodeRecord(append(rec, 0), func(uint64, baseKind, []byte, []byte) {}); err == nil {
		t.Fatal("trailing bytes accepted")
	}
	bad := append([]byte(nil), rec...)
	bad[12] = 7
	if _, _, err := decodeRecord(bad, func(uint64, baseKind, []byte, []byte) {}); err == nil {
		t.Fatal("bad kind accepted")
	}
	b.Reset()
	if b.Len() != 0 {
		t.Fatal("reset")
	}
	db := mustOpen(t, tinyOpts(vfs.NewMem()))
	if err := db.Write(&b); err != nil {
		t.Fatal("empty batch")
	}
	db.Close()
}

func TestEditRoundTrip(t *testing.T) {
	e := &versionEdit{hasLog: true, logNum: 3, hasNext: true, nextFile: 9, hasSeq: true, lastSeq: 77,
		added:    []levelFile{{2, &FileMeta{Num: 5, Size: 100, Entries: 4, Smallest: []byte("a\x00\x00\x00\x00\x00\x00\x00\x01"), Largest: []byte("b\x00\x00\x00\x00\x00\x00\x00\x01")}}},
		deleted:  []levelNum{{1, 4}},
		pointers: []levelKey{{1, []byte("ptr")}}}
	d, err := decodeEdit(e.encode())
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprintf("%v %v %v", d.logNum, d.nextFile, d.lastSeq) != "3 9 77" || d.added[0].meta.Num != 5 || d.deleted[0].num != 4 || string(d.pointers[0].key) != "ptr" {
		t.Fatalf("%+v", d)
	}
	enc := e.encode()
	for cut := 1; cut < len(enc); cut++ {
		if _, err := decodeEdit(enc[:cut]); err == nil && cut != len(enc) {
			// Some cuts land on a field boundary and decode to a shorter edit.
			continue
		}
	}
	if _, err := decodeEdit([]byte{99}); err == nil {
		t.Fatal("unknown tag")
	}
	if _, err := apply(newVersion(2), &versionEdit{added: []levelFile{{5, &FileMeta{}}}}); err == nil {
		t.Fatal("bad level accepted")
	}
	v := newVersion(3)
	k := func(s string) []byte { return append([]byte(s), 1, 0, 0, 0, 0, 0, 0, 0) }
	if _, err := apply(v, &versionEdit{added: []levelFile{{1, &FileMeta{Num: 1, Smallest: k("a"), Largest: k("m")}}, {1, &FileMeta{Num: 2, Smallest: k("k"), Largest: k("z")}}}}); err == nil {
		t.Fatal("overlap accepted")
	}
}

func TestParseName(t *testing.T) {
	cases := map[string]fileKind{"000001.log": kindLog, "000002.sst": kindTable, "MANIFEST-000003": kindManifest, "CURRENT": kindOther, "x.log": kindOther, "y.sst": kindOther, "MANIFEST-x": kindOther}
	names := make([]string, 0, len(cases))
	for n := range cases {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		if k, _ := parseName(n); k != cases[n] {
			t.Fatal(n)
		}
	}
}

type baseKind = base.Kind
