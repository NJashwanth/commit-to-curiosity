package sstable

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand/v2"
	"sort"
	"testing"

	"tinylsm/base"
	"tinylsm/vfs"
)

type kv struct{ k, v []byte }

func randomEntries(rng *rand.Rand, n int) []kv {
	seen := map[string]bool{}
	var out []kv
	for len(out) < n {
		uk := fmt.Sprintf("user%05d", rng.IntN(n))
		seq := uint64(rng.IntN(1000))
		ik := base.MakeKey(nil, []byte(uk), seq, base.Kind(rng.IntN(2)))
		if seen[string(ik[:len(ik)-1])] {
			continue
		}
		seen[string(ik[:len(ik)-1])] = true
		out = append(out, kv{ik, bytes.Repeat([]byte{byte(len(out))}, rng.IntN(300))})
	}
	sort.Slice(out, func(i, j int) bool { return base.Compare(out[i].k, out[j].k) < 0 })
	return out
}

func build(t *testing.T, fs vfs.FS, name string, entries []kv, opts Options) Meta {
	t.Helper()
	f, err := fs.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	w := NewWriter(f, opts)
	for _, e := range entries {
		if err := w.Add(e.k, e.v); err != nil {
			t.Fatal(err)
		}
	}
	if w.EstimatedSize() == 0 && len(entries) > 0 {
		t.Fatal("estimate")
	}
	m, err := w.Finish()
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func open(t *testing.T, fs vfs.FS, name string, cache *Cache, st *Stats) *Reader {
	t.Helper()
	f, err := fs.Open(name)
	if err != nil {
		t.Fatal(err)
	}
	r, err := Open(f, 1, cache, st)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestRoundTripSeekAndGet(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, opts := range []Options{{}, {BlockSize: 256, RestartInterval: 3, BloomBitsPerKey: 10}, {BlockSize: 1, RestartInterval: 1}} {
		fs := vfs.NewMem()
		entries := randomEntries(rng, 3000)
		m := build(t, fs, "t", entries, opts)
		if m.Entries != uint64(len(entries)) || !bytes.Equal(m.Smallest, entries[0].k) || !bytes.Equal(m.Largest, entries[len(entries)-1].k) {
			t.Fatal("meta")
		}
		st := &Stats{}
		r := open(t, fs, "t", NewCache(1<<20), st)
		if r.Entries() != m.Entries {
			t.Fatal("entries")
		}
		it := r.NewIter()
		i := 0
		for it.First(); it.Valid(); it.Next() {
			if !bytes.Equal(it.Key(), entries[i].k) || !bytes.Equal(it.Value(), entries[i].v) {
				t.Fatalf("entry %d", i)
			}
			i++
		}
		if i != len(entries) || it.Err() != nil || it.Close() != nil {
			t.Fatal("iteration", i, it.Err())
		}
		for trial := 0; trial < 2000; trial++ {
			target := base.SeekKey([]byte(fmt.Sprintf("user%05d", rng.IntN(3100))), uint64(rng.IntN(1100)))
			want := sort.Search(len(entries), func(i int) bool { return base.Compare(entries[i].k, target) >= 0 })
			it.SeekGE(target)
			if want == len(entries) {
				if it.Valid() {
					t.Fatal("expected end")
				}
				continue
			}
			if !it.Valid() || !bytes.Equal(it.Key(), entries[want].k) {
				t.Fatalf("seek %s", base.Format(target))
			}
			k, v, found, err := r.Get(target)
			if err != nil {
				t.Fatal(err)
			}
			// With a filter, a miss on a user key that is absent is allowed.
			if found && (!bytes.Equal(k, entries[want].k) || !bytes.Equal(v, entries[want].v)) {
				t.Fatal("get mismatch")
			}
			if !found && bytes.Equal(base.UserKey(entries[want].k), base.UserKey(target)) {
				t.Fatal("false negative")
			}
		}
		if st.BlockReads.Load() == 0 || st.CacheHits.Load() == 0 {
			t.Fatal("stats not counted")
		}
		if opts.BloomBitsPerKey > 0 && st.BloomNegatives.Load() == 0 {
			t.Fatal("filter never helped")
		}
		r.Close()
	}
}

func TestEmptyTableAndOrderCheck(t *testing.T) {
	fs := vfs.NewMem()
	build(t, fs, "empty", nil, Options{BloomBitsPerKey: 10})
	r := open(t, fs, "empty", nil, nil)
	it := r.NewIter()
	it.First()
	if it.Valid() {
		t.Fatal("empty table has entries")
	}
	if _, _, found, err := r.Get(base.SeekKey([]byte("a"), 1)); found || err != nil {
		t.Fatal("empty get")
	}
	f, _ := fs.Create("bad")
	w := NewWriter(f, Options{})
	w.Add(base.MakeKey(nil, []byte("b"), 1, base.KindSet), nil)
	if err := w.Add(base.MakeKey(nil, []byte("a"), 1, base.KindSet), nil); err == nil {
		t.Fatal("out of order accepted")
	}
	if err := w.Add(base.MakeKey(nil, []byte("c"), 1, base.KindSet), nil); err == nil {
		t.Fatal("error not sticky")
	}
}

func TestCorruptionIsDetected(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	fs := vfs.NewMem()
	entries := randomEntries(rng, 500)
	build(t, fs, "t", entries, Options{BlockSize: 512, BloomBitsPerKey: 10})
	f, _ := fs.Open("t")
	img := make([]byte, f.Size())
	f.ReadAt(img, 0)
	detected := 0
	for trial := 0; trial < 300; trial++ {
		b := append([]byte(nil), img...)
		b[rng.IntN(len(b))] ^= byte(1 + rng.IntN(255))
		cfs := vfs.NewMem()
		w, _ := cfs.Create("t")
		w.Write(b)
		cf, _ := cfs.Open("t")
		r, err := Open(cf, 1, nil, nil)
		if err != nil {
			detected++
			continue
		}
		it := r.NewIter()
		n := 0
		for it.First(); it.Valid(); it.Next() {
			n++
		}
		if it.Err() != nil {
			detected++
			continue
		}
		// A flip in the filter can only add false positives, a flip in the
		// footer's entry count changes nothing else: both are harmless.
		if n != len(entries) {
			t.Fatalf("silent corruption: %d entries", n)
		}
	}
	t.Logf("detected %d of 300", detected)
	if detected < 250 {
		t.Fatalf("only %d of 300 corruptions detected", detected)
	}
	for _, cut := range []int{0, 10, footerLen - 1} {
		cfs := vfs.NewMem()
		w, _ := cfs.Create("t")
		w.Write(img[:cut])
		cf, _ := cfs.Open("t")
		if _, err := Open(cf, 1, nil, nil); !errors.Is(err, ErrCorrupt) {
			t.Fatal("short file", err)
		}
	}
}

func TestWriteErrorsPropagate(t *testing.T) {
	for failAt := int64(1); failAt < 8; failAt++ {
		fs := vfs.NewMem()
		f, _ := fs.Create("t")
		fs.FailAt = fs.Ops() + failAt
		w := NewWriter(f, Options{BlockSize: 64, BloomBitsPerKey: 10})
		var err error
		for i := 0; i < 20 && err == nil; i++ {
			err = w.Add(base.MakeKey(nil, []byte(fmt.Sprintf("k%03d", i)), 1, base.KindSet), make([]byte, 30))
		}
		if _, ferr := w.Finish(); ferr == nil {
			t.Fatalf("failAt %d: no error", failAt)
		}
	}
}

func TestCacheLRU(t *testing.T) {
	c := NewCache(100)
	c.put(1, 0, make([]byte, 40))
	c.put(1, 40, make([]byte, 40))
	c.put(1, 40, make([]byte, 40)) // duplicate ignored
	if c.get(1, 0) == nil {
		t.Fatal("miss")
	}
	c.put(2, 0, make([]byte, 40)) // evicts (1,40), the least recently used
	if c.get(1, 40) != nil || c.get(1, 0) == nil || c.get(2, 0) == nil {
		t.Fatal("lru order")
	}
	c.put(3, 0, make([]byte, 500)) // larger than the cache: not stored
	if c.get(3, 0) != nil || c.Used() != 80 {
		t.Fatal("oversized", c.Used())
	}
	c.Evict(1)
	if c.get(1, 0) != nil || c.Used() != 40 {
		t.Fatal("evict")
	}
	var nc *Cache
	nc.put(1, 0, []byte{1})
	nc.Evict(1)
	if nc.get(1, 0) != nil || nc.Used() != 0 {
		t.Fatal("nil cache")
	}
}

func TestBlockParseErrors(t *testing.T) {
	if _, err := parseBlock([]byte{1}); err == nil {
		t.Fatal("short")
	}
	if _, err := parseBlock([]byte{0, 0, 0, 0}); err == nil {
		t.Fatal("zero restarts")
	}
	if _, err := decodeHandle(nil); err == nil {
		t.Fatal("handle")
	}
	if _, err := decodeHandle([]byte{5}); err == nil {
		t.Fatal("handle size")
	}
	// An entry claiming more shared bytes than the previous key has.
	b, _ := parseBlock([]byte{9, 1, 0, 'x', 0, 0, 0, 0, 1, 0, 0, 0})
	it := b.iter()
	it.First()
	if it.Valid() || it.err == nil {
		t.Fatal("bad entry accepted")
	}
	it.SeekGE([]byte("a"))
	if it.Valid() {
		t.Fatal("seek on bad block")
	}
}

func TestInfo(t *testing.T) {
	fs := vfs.NewMem()
	entries := randomEntries(rand.New(rand.NewPCG(9, 9)), 400)
	build(t, fs, "t", entries, Options{BlockSize: 512, BloomBitsPerKey: 10})
	in := open(t, fs, "t", nil, nil).Info()
	if in.Entries != 400 || in.DataBlocks < 10 || in.FilterK != 7 || in.FilterBytes == 0 || in.IndexBytes == 0 || in.Size == 0 {
		t.Fatalf("%+v", in)
	}
}
