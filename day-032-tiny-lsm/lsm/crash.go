package lsm

import (
	"fmt"
	"math/rand/v2"

	"tinylsm/bloom"
	"tinylsm/vfs"
)

// CrashResult is the outcome of one crash-recovery trial.
type CrashResult struct {
	Seed      uint64
	FSOps     int64 // filesystem operations in the whole run
	CrashAt   int64 // the operation after which power was lost
	Completed int   // writes that had returned before the crash
	Recovered int   // the recovered state equals the state after this many writes
	Phase     string
	Recovery  Recovery
	Err       error
}

// stateHash is an order-independent hash of a key/value map: the XOR of
// one hash per pair, updated in O(1) per write.
type stateHash struct {
	h uint64
	m map[string]string
}

func pairHash(k, v string) uint64 { return bloom.Hash([]byte(k + "\x00" + v)) }

func (s *stateHash) put(k, v string) {
	if old, ok := s.m[k]; ok {
		s.h ^= pairHash(k, old)
	}
	s.m[k] = v
	s.h ^= pairHash(k, v)
}

func (s *stateHash) del(k string) {
	if old, ok := s.m[k]; ok {
		s.h ^= pairHash(k, old)
		delete(s.m, k)
	}
}

// CrashOptions are the small settings the crash trials use, so that a
// few thousand writes run through many flushes and compactions.
func CrashOptions(fs vfs.FS, sync bool) *Options {
	return &Options{
		FS: fs, Sync: sync, MemtableSize: 2 << 10, BlockSize: 256, RestartInterval: 4,
		L0Trigger: 3, LevelBaseSize: 8 << 10, LevelMultiplier: 4, TargetFileSize: 2 << 10,
		NumLevels: 5, BlockCacheSize: 16 << 10, ManifestRollSize: 4 << 10,
	}
}

// workload runs n random writes (plus flushes, full compactions and
// reopens) and returns the state hash after each write and the
// filesystem operation count when each write returned.
func workload(fs *vfs.MemFS, seed uint64, n int, sync bool) (hashes []uint64, doneAt []int64, err error) {
	rng := rand.New(rand.NewPCG(seed, 7))
	opts := CrashOptions(fs, sync)
	db, err := Open("", opts)
	if err != nil {
		return nil, nil, err
	}
	st := &stateHash{m: map[string]string{}}
	hashes = append(hashes, st.h)
	doneAt = append(doneAt, fs.Ops())
	key := func() string { return fmt.Sprintf("k%03d", rng.IntN(300)) }
	for i := 0; i < n; i++ {
		switch r := rng.IntN(100); {
		case r < 60:
			k, v := key(), fmt.Sprintf("v%d.%d", i, rng.IntN(1<<20))
			err = db.Put([]byte(k), []byte(v))
			st.put(k, v)
		case r < 80:
			k := key()
			err = db.Delete([]byte(k))
			st.del(k)
		default:
			var b Batch
			for j := 0; j < 1+rng.IntN(6); j++ {
				k := key()
				if rng.IntN(3) == 0 {
					b.Delete([]byte(k))
					st.del(k)
				} else {
					v := fmt.Sprintf("b%d.%d", i, j)
					b.Put([]byte(k), []byte(v))
					st.put(k, v)
				}
			}
			err = db.Write(&b)
		}
		if err != nil {
			return nil, nil, err
		}
		// Housekeeping between writes; it changes no state.
		switch rng.IntN(200) {
		case 0:
			err = db.Flush()
		case 1:
			err = db.CompactAll()
		case 2:
			if err = db.Close(); err == nil {
				db, err = Open("", opts)
			}
		}
		if err != nil {
			return nil, nil, err
		}
		hashes = append(hashes, st.h)
		doneAt = append(doneAt, fs.Ops())
	}
	return hashes, doneAt, db.Close()
}

// RunCrash runs a workload, cuts the power after a random filesystem
// operation (possibly in the middle of a flush, a compaction or a
// manifest write), reopens the store from what survived and checks that
// it holds exactly the state after some prefix of the writes. With sync
// on, that prefix must include every write that had returned.
func RunCrash(seed uint64, n int, sync bool) CrashResult {
	res := CrashResult{Seed: seed}
	// A dry run counts the filesystem operations; the run is deterministic.
	dry := vfs.NewMem()
	if _, _, err := workload(dry, seed, n, sync); err != nil {
		res.Err = fmt.Errorf("dry run: %w", err)
		return res
	}
	res.FSOps = dry.Ops()
	rng := rand.New(rand.NewPCG(seed, 11))
	res.CrashAt = 1 + rng.Int64N(res.FSOps)

	fs := vfs.NewMem()
	fs.SetCrashPoint(res.CrashAt, rng)
	hashes, doneAt, err := workload(fs, seed, n, sync)
	if err != nil {
		res.Err = err
		return res
	}
	img := fs.CrashImage()
	for res.Completed < n && doneAt[res.Completed+1] <= res.CrashAt {
		res.Completed++
	}
	res.Phase = phaseOf(img)

	db, err := Open("", CrashOptions(img, sync))
	if err != nil {
		res.Err = fmt.Errorf("reopen after crash at op %d: %w", res.CrashAt, err)
		return res
	}
	defer db.Close()
	res.Recovery = db.Stats().Recovery
	got := &stateHash{m: map[string]string{}}
	it := db.NewIter(nil)
	for it.First(); it.Valid(); it.Next() {
		got.put(string(it.Key()), string(it.Value()))
	}
	if err := it.Close(); err != nil {
		res.Err = err
		return res
	}
	lo := 0
	if sync {
		lo = res.Completed
	}
	hi := min(n, res.Completed+1)
	res.Recovered = -1
	for k := hi; k >= lo; k-- {
		if hashes[k] == got.h {
			res.Recovered = k
			break
		}
	}
	if res.Recovered < 0 {
		res.Err = fmt.Errorf("crash at fs op %d of %d: recovered %d keys matching no state between write %d and %d",
			res.CrashAt, res.FSOps, len(got.m), lo, hi)
		return res
	}
	// The recovered store must keep working.
	if err := db.Put([]byte("after-crash"), []byte("ok")); err != nil {
		res.Err = err
		return res
	}
	if err := db.CompactAll(); err != nil {
		res.Err = err
		return res
	}
	if v, err := db.Get([]byte("after-crash")); err != nil || string(v) != "ok" {
		res.Err = fmt.Errorf("write after recovery lost: %v", err)
	}
	return res
}

// phaseOf names what the store was doing when the image was taken,
// judged from the files present: a rough label for reports.
func phaseOf(img *vfs.MemFS) string {
	names, _ := img.List()
	for _, n := range names {
		if n == currentName+".tmp" {
			return "switching manifest"
		}
	}
	return "-"
}
