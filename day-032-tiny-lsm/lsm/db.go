// Package lsm is a log-structured merge-tree key/value store.
//
// Writes go to a write-ahead log and a memtable. A full memtable becomes
// a table in level 0; when a level grows past its target size, a
// compaction merges some of its tables into the next level. Reads check
// the memtable, then L0 from newest to oldest, then at most one table in
// each deeper level, using each table's Bloom filter to skip it without
// reading a block. A manifest log records every change to the set of
// tables so the store can be reopened after a crash.
package lsm

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"sync"

	"tinylsm/base"
	"tinylsm/memtable"
	"tinylsm/sstable"
	"tinylsm/vfs"
	"tinylsm/wal"
)

// ErrNotFound is returned by Get for a missing or deleted key.
var ErrNotFound = errors.New("lsm: not found")

// ErrClosed is returned after Close.
var ErrClosed = errors.New("lsm: closed")

// DB is an open store. It is safe for concurrent use; writes are
// serialized and readers do not block each other.
type DB struct {
	opts Options
	fs   vfs.FS

	mu          sync.Mutex
	mem         *memtable.Skiplist
	memSeed     uint64
	walW        *wal.Writer
	walNum      uint64
	logNum      uint64 // oldest log still needed (from the manifest)
	manifest    *wal.Writer
	manifestNum uint64
	current     *Version
	live        map[*Version]struct{}
	nextFile    uint64
	lastSeq     uint64
	compactPtr  [][]byte
	snapshots   map[*Snapshot]struct{}
	err         error // sticky write error
	closed      bool

	tmu    sync.Mutex
	tables map[uint64]*sstable.Reader
	cache  *sstable.Cache
	rstats sstable.Stats

	stats    counters
	recovery Recovery
}

// Recovery says what Open found.
type Recovery struct {
	LogsReplayed    int
	BatchesReplayed int
	TornTail        bool // a log ended in a partial record, which was dropped
	ManifestTorn    bool
}

func logName(n uint64) string      { return fmt.Sprintf("%06d.log", n) }
func tableName(n uint64) string    { return fmt.Sprintf("%06d.sst", n) }
func manifestName(n uint64) string { return fmt.Sprintf("MANIFEST-%06d", n) }

const currentName = "CURRENT"

type fileKind int

const (
	kindOther fileKind = iota
	kindLog
	kindTable
	kindManifest
)

func parseName(name string) (fileKind, uint64) {
	num := func(s string) (uint64, bool) {
		n, err := strconv.ParseUint(s, 10, 64)
		return n, err == nil
	}
	switch {
	case strings.HasSuffix(name, ".log"):
		if n, ok := num(strings.TrimSuffix(name, ".log")); ok {
			return kindLog, n
		}
	case strings.HasSuffix(name, ".sst"):
		if n, ok := num(strings.TrimSuffix(name, ".sst")); ok {
			return kindTable, n
		}
	case strings.HasPrefix(name, "MANIFEST-"):
		if n, ok := num(strings.TrimPrefix(name, "MANIFEST-")); ok {
			return kindManifest, n
		}
	}
	return kindOther, 0
}

// Open opens or creates the store in dir (or in opts.FS if set).
func Open(dir string, opts *Options) (*DB, error) {
	var o Options
	if opts != nil {
		o = *opts
	}
	o = o.withDefaults()
	if o.FS == nil {
		fs, err := vfs.OS(dir)
		if err != nil {
			return nil, err
		}
		o.FS = fs
	}
	db := &DB{
		opts:       o,
		fs:         o.FS,
		live:       map[*Version]struct{}{},
		snapshots:  map[*Snapshot]struct{}{},
		tables:     map[uint64]*sstable.Reader{},
		cache:      sstable.NewCache(o.BlockCacheSize),
		compactPtr: make([][]byte, o.NumLevels),
		nextFile:   1,
	}
	if err := db.recover(); err != nil {
		db.closeFiles()
		return nil, err
	}
	db.mu.Lock()
	defer db.mu.Unlock()
	if err := db.maybeCompact(); err != nil {
		db.closeFiles()
		return nil, err
	}
	return db, nil
}

func (db *DB) recover() error {
	names, err := db.fs.List()
	if err != nil {
		return err
	}
	v := newVersion(db.opts.NumLevels)
	hasCurrent := false
	for _, n := range names {
		if n == currentName {
			hasCurrent = true
		}
	}
	if hasCurrent {
		if v, err = db.replayManifest(); err != nil {
			return err
		}
	}
	// Never reuse the number of a file left behind by a crash.
	var logs []uint64
	for _, n := range names {
		kind, num := parseName(n)
		if kind != kindOther && num >= db.nextFile {
			db.nextFile = num + 1
		}
		if kind == kindLog && num >= db.logNum {
			logs = append(logs, num)
		}
	}
	db.memSeed = 1
	mem := memtable.New(db.memSeed)
	for _, num := range logs { // names are sorted, so logs are in order
		torn, err := db.replayLog(num, mem)
		if err != nil {
			return err
		}
		db.recovery.LogsReplayed++
		if torn {
			db.recovery.TornTail = true
			break // anything after a torn record would not be a prefix
		}
	}
	db.current = v
	v.refs = 1
	db.live[v] = struct{}{}
	if mem.Len() > 0 {
		meta, err := db.writeTable(mem.NewIter())
		if err != nil {
			return err
		}
		db.stats.flushes++
		db.stats.flushBytes += int64(meta.Size)
		nv, err := apply(v, &versionEdit{added: []levelFile{{0, meta}}})
		if err != nil {
			return err
		}
		db.installVersion(nv)
	}
	db.mem = memtable.New(db.nextMemSeed())
	if err := db.newLog(); err != nil {
		return err
	}
	db.logNum = db.walNum
	if err := db.writeNewManifest(); err != nil {
		return err
	}
	db.deleteObsolete()
	return nil
}

func (db *DB) nextMemSeed() uint64 {
	db.memSeed++
	return db.memSeed
}

func (db *DB) replayManifest() (*Version, error) {
	cur, err := db.fs.Open(currentName)
	if err != nil {
		return nil, err
	}
	buf := make([]byte, cur.Size())
	if _, err := cur.ReadAt(buf, 0); err != nil && err != io.EOF {
		cur.Close()
		return nil, err
	}
	cur.Close()
	kind, num := parseName(strings.TrimSpace(string(buf)))
	if kind != kindManifest {
		return nil, fmt.Errorf("lsm: CURRENT names %q", buf)
	}
	f, err := db.fs.Open(manifestName(num))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	v := newVersion(db.opts.NumLevels)
	r := wal.NewReader(f)
	for {
		rec, err := r.Next()
		if err == io.EOF {
			break
		}
		if errors.Is(err, wal.ErrTorn) {
			db.recovery.ManifestTorn = true
			break
		}
		if err != nil {
			return nil, fmt.Errorf("lsm: manifest: %w", err)
		}
		e, err := decodeEdit(rec)
		if err != nil {
			return nil, err
		}
		if v, err = apply(v, e); err != nil {
			return nil, err
		}
		db.absorb(e)
	}
	db.manifestNum = num
	return v, nil
}

// absorb copies the counters of an edit.
func (db *DB) absorb(e *versionEdit) {
	if e.hasLog {
		db.logNum = e.logNum
	}
	if e.hasNext {
		db.nextFile = max(db.nextFile, e.nextFile)
	}
	if e.hasSeq {
		db.lastSeq = max(db.lastSeq, e.lastSeq)
	}
	for _, p := range e.pointers {
		if p.level < len(db.compactPtr) {
			db.compactPtr[p.level] = p.key
		}
	}
}

func (db *DB) replayLog(num uint64, mem *memtable.Skiplist) (torn bool, err error) {
	f, err := db.fs.Open(logName(num))
	if err != nil {
		return false, err
	}
	defer f.Close()
	r := wal.NewReader(f)
	for {
		rec, err := r.Next()
		if err == io.EOF {
			return false, nil
		}
		if errors.Is(err, wal.ErrTorn) {
			return true, nil
		}
		if err != nil {
			return false, fmt.Errorf("lsm: log %d: %w", num, err)
		}
		seq, count, err := decodeRecord(rec, func(seq uint64, kind base.Kind, key, value []byte) {
			mem.Add(base.MakeKey(nil, key, seq, kind), value)
		})
		if err != nil {
			return false, fmt.Errorf("lsm: log %d: %w", num, err)
		}
		if count > 0 {
			db.lastSeq = max(db.lastSeq, seq+uint64(count)-1)
		}
		db.recovery.BatchesReplayed++
	}
}

func (db *DB) newLog() error {
	num := db.nextFile
	db.nextFile++
	f, err := db.fs.Create(logName(num))
	if err != nil {
		return err
	}
	db.walW = wal.NewWriter(f)
	db.walNum = num
	return nil
}

// writeNewManifest writes a manifest holding the whole current state and
// points CURRENT at it.
func (db *DB) writeNewManifest() error {
	num := db.nextFile
	db.nextFile++
	f, err := db.fs.Create(manifestName(num))
	if err != nil {
		return err
	}
	w := wal.NewWriter(f)
	e := &versionEdit{hasLog: true, logNum: db.logNum, hasNext: true, nextFile: db.nextFile, hasSeq: true, lastSeq: db.lastSeq}
	for l, k := range db.compactPtr {
		if k != nil {
			e.pointers = append(e.pointers, levelKey{l, k})
		}
	}
	for l, files := range db.current.Levels {
		for _, m := range files {
			e.added = append(e.added, levelFile{l, m})
		}
	}
	if err := w.Add(e.encode()); err == nil {
		err = w.Sync()
	}
	if err != nil {
		w.Close()
		return err
	}
	// CURRENT is replaced atomically: write a temporary file, sync it, rename.
	tmp, err := db.fs.Create(currentName + ".tmp")
	if err != nil {
		w.Close()
		return err
	}
	_, err = tmp.Write([]byte(manifestName(num) + "\n"))
	if err == nil {
		err = tmp.Sync()
	}
	tmp.Close()
	if err == nil {
		err = db.fs.Rename(currentName+".tmp", currentName)
	}
	if err != nil {
		w.Close()
		return err
	}
	if db.manifest != nil {
		db.manifest.Close()
	}
	db.manifest, db.manifestNum = w, num
	return nil
}

// logAndApply records an edit in the manifest and installs the result.
func (db *DB) logAndApply(e *versionEdit) error {
	nv, err := apply(db.current, e)
	if err != nil {
		return err
	}
	e.hasNext, e.nextFile = true, db.nextFile
	e.hasSeq, e.lastSeq = true, db.lastSeq
	if err := db.manifest.Add(e.encode()); err != nil {
		return err
	}
	if err := db.manifest.Sync(); err != nil {
		return err
	}
	db.absorb(e)
	db.installVersion(nv)
	if db.manifest.Size() > db.opts.ManifestRollSize {
		return db.writeNewManifest()
	}
	return nil
}

func (db *DB) installVersion(nv *Version) {
	nv.refs++
	db.live[nv] = struct{}{}
	old := db.current
	db.current = nv
	db.unrefLocked(old)
}

func (db *DB) unrefLocked(v *Version) {
	v.refs--
	if v.refs == 0 {
		delete(db.live, v)
	}
}

// deleteObsolete removes tables no live version uses, logs that are
// fully flushed and old manifests. Called with db.mu held.
func (db *DB) deleteObsolete() {
	live := map[uint64]bool{}
	for v := range db.live {
		for _, files := range v.Levels {
			for _, f := range files {
				live[f.Num] = true
			}
		}
	}
	names, err := db.fs.List()
	if err != nil {
		return
	}
	for _, n := range names {
		kind, num := parseName(n)
		remove := false
		switch kind {
		case kindTable:
			remove = !live[num]
			if remove {
				db.tmu.Lock()
				if r := db.tables[num]; r != nil {
					r.Close()
					delete(db.tables, num)
				}
				db.tmu.Unlock()
				db.cache.Evict(num)
			}
		case kindLog:
			remove = num < db.logNum && num != db.walNum
		case kindManifest:
			remove = num != db.manifestNum
		default:
			remove = n == currentName+".tmp"
		}
		if remove {
			db.fs.Remove(n)
		}
	}
}

// table returns the open reader for a table, opening it on first use.
func (db *DB) table(num uint64) (*sstable.Reader, error) {
	db.tmu.Lock()
	defer db.tmu.Unlock()
	if r := db.tables[num]; r != nil {
		return r, nil
	}
	f, err := db.fs.Open(tableName(num))
	if err != nil {
		return nil, err
	}
	r, err := sstable.Open(f, num, db.cache, &db.rstats)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("lsm: table %d: %w", num, err)
	}
	db.tables[num] = r
	return r, nil
}

func (db *DB) tableOptions() sstable.Options {
	return sstable.Options{BlockSize: db.opts.BlockSize, RestartInterval: db.opts.RestartInterval, BloomBitsPerKey: db.opts.BloomBitsPerKey}
}

// writeTable writes every entry of it into one new table.
func (db *DB) writeTable(it internalIter) (*FileMeta, error) {
	num := db.nextFile
	db.nextFile++
	f, err := db.fs.Create(tableName(num))
	if err != nil {
		return nil, err
	}
	w := sstable.NewWriter(f, db.tableOptions())
	for it.First(); it.Valid(); it.Next() {
		if err := w.Add(it.Key(), it.Value()); err != nil {
			w.Finish()
			return nil, err
		}
	}
	m, err := w.Finish()
	if err != nil {
		return nil, err
	}
	return &FileMeta{Num: num, Size: m.Size, Entries: m.Entries, Smallest: m.Smallest, Largest: m.Largest}, nil
}

// Put sets key to value.
func (db *DB) Put(key, value []byte) error {
	var b Batch
	b.Put(key, value)
	return db.Write(&b)
}

// Delete removes key.
func (db *DB) Delete(key []byte) error {
	var b Batch
	b.Delete(key)
	return db.Write(&b)
}

// Write applies a batch atomically.
func (db *DB) Write(b *Batch) error {
	if b.count == 0 {
		return nil
	}
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if db.err != nil {
		return db.err
	}
	seq := db.lastSeq + 1
	rec := b.record(seq)
	if err := db.walW.Add(rec); err != nil {
		db.err = err
		return err
	}
	if db.opts.Sync {
		if err := db.walW.Sync(); err != nil {
			db.err = err
			return err
		}
	}
	decodeRecord(rec, func(seq uint64, kind base.Kind, key, value []byte) {
		db.mem.Add(base.MakeKey(nil, key, seq, kind), value)
	})
	db.lastSeq += uint64(b.count)
	db.stats.userBytes += b.userBytes
	db.stats.walBytes += int64(len(rec)) // header bytes counted in the log size
	if db.mem.Bytes() >= db.opts.MemtableSize {
		if err := db.flushLocked(); err != nil {
			db.err = err
			return err
		}
		if err := db.maybeCompact(); err != nil {
			db.err = err
			return err
		}
	}
	return nil
}

// Flush writes the memtable to a level 0 table now.
func (db *DB) Flush() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if err := db.flushLocked(); err != nil {
		return err
	}
	return db.maybeCompact()
}

// flushLocked turns the memtable into an L0 table and starts a new log.
func (db *DB) flushLocked() error {
	if db.mem.Len() == 0 {
		return nil
	}
	// Sync the old log first. With flushes done inline, nothing reaches
	// the new log before the flush is recorded, so this is belt and
	// braces; with a background flush it is what keeps recovery a prefix.
	if err := db.walW.Sync(); err != nil {
		return err
	}
	db.walW.Close()
	if err := db.newLog(); err != nil {
		return err
	}
	meta, err := db.writeTable(db.mem.NewIter())
	if err != nil {
		return err
	}
	if err := db.logAndApply(&versionEdit{hasLog: true, logNum: db.walNum, added: []levelFile{{0, meta}}}); err != nil {
		return err
	}
	db.stats.flushes++
	db.stats.flushBytes += int64(meta.Size)
	db.mem = memtable.New(db.nextMemSeed())
	db.deleteObsolete()
	return nil
}

// Get returns the value for key.
func (db *DB) Get(key []byte) ([]byte, error) { return db.get(key, nil) }

func (db *DB) get(key []byte, snap *Snapshot) ([]byte, error) {
	db.mu.Lock()
	if db.closed {
		db.mu.Unlock()
		return nil, ErrClosed
	}
	mem, v, seq := db.mem, db.current, db.lastSeq
	if snap != nil {
		seq = snap.seq
	}
	v.refs++
	db.stats.gets.Add(1)
	db.mu.Unlock()
	defer db.unref(v)

	seek := base.SeekKey(key, seq)
	it := mem.NewIter()
	it.SeekGE(seek)
	if it.Valid() && bytes.Equal(base.UserKey(it.Key()), key) {
		return result(it.Key(), it.Value())
	}
	probe := func(f *FileMeta) ([]byte, bool, error) {
		r, err := db.table(f.Num)
		if err != nil {
			return nil, false, err
		}
		db.stats.tableProbes.Add(1)
		k, val, found, err := r.Get(seek)
		if err != nil || !found || !bytes.Equal(base.UserKey(k), key) {
			return nil, false, err
		}
		val, err = result(k, val)
		return val, true, err
	}
	l0 := v.Levels[0]
	for i := len(l0) - 1; i >= 0; i-- { // newest first
		f := l0[i]
		if bytes.Compare(key, f.smallestUK()) < 0 || bytes.Compare(key, f.largestUK()) > 0 {
			continue
		}
		if val, done, err := probe(f); done || err != nil {
			return val, err
		}
	}
	for l := 1; l < len(v.Levels); l++ {
		if f := v.fileFor(l, key); f != nil {
			if val, done, err := probe(f); done || err != nil {
				return val, err
			}
		}
	}
	return nil, ErrNotFound
}

func result(ikey, value []byte) ([]byte, error) {
	if base.KindOf(ikey) == base.KindDelete {
		return nil, ErrNotFound
	}
	return append([]byte(nil), value...), nil
}

func (db *DB) unref(v *Version) {
	db.mu.Lock()
	defer db.mu.Unlock()
	db.unrefLocked(v)
	if v.refs == 0 && !db.closed {
		db.deleteObsolete()
	}
}

// Snapshot is a consistent, read-only view of the store at one moment.
// Compactions keep every version of a key that a live snapshot can see.
type Snapshot struct {
	db  *DB
	seq uint64
}

// NewSnapshot captures the current state. Release it when done.
func (db *DB) NewSnapshot() *Snapshot {
	db.mu.Lock()
	defer db.mu.Unlock()
	s := &Snapshot{db: db, seq: db.lastSeq}
	db.snapshots[s] = struct{}{}
	return s
}

// Get reads a key as of the snapshot.
func (s *Snapshot) Get(key []byte) ([]byte, error) { return s.db.get(key, s) }

// Release lets compactions drop versions only this snapshot needed.
func (s *Snapshot) Release() {
	s.db.mu.Lock()
	defer s.db.mu.Unlock()
	delete(s.db.snapshots, s)
}

// smallestSnapshot is the oldest sequence number any reader may need.
func (db *DB) smallestSnapshot() uint64 {
	seq := db.lastSeq
	for s := range db.snapshots {
		seq = min(seq, s.seq)
	}
	return seq
}

// Close syncs the log and closes every file.
func (db *DB) Close() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	db.closed = true
	var err error
	if db.err == nil {
		err = db.walW.Sync()
	}
	db.closeFiles()
	return err
}

func (db *DB) closeFiles() {
	if db.walW != nil {
		db.walW.Close()
	}
	if db.manifest != nil {
		db.manifest.Close()
	}
	db.tmu.Lock()
	for n, r := range db.tables {
		r.Close()
		delete(db.tables, n)
	}
	db.tmu.Unlock()
}
