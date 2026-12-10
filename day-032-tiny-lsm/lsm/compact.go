package lsm

import (
	"bytes"
	"sort"

	"tinylsm/base"
	"tinylsm/sstable"
)

type compaction struct {
	level  int // inputs[0] are in level, inputs[1] in level+1
	inputs [2][]*FileMeta
	manual bool
}

// score is how far over its target a level is; compaction starts at 1.
func (db *DB) score(v *Version, l int) float64 {
	if l == 0 {
		return float64(len(v.Levels[0])) / float64(db.opts.L0Trigger)
	}
	if l == len(v.Levels)-1 {
		return 0 // the last level has nowhere to go
	}
	return float64(levelBytes(v.Levels[l])) / float64(db.opts.maxBytes(l))
}

// pickCompaction chooses the level with the highest score >= 1.
func (db *DB) pickCompaction() *compaction {
	v := db.current
	best, bestScore := -1, 1.0
	for l := 0; l < len(v.Levels)-1; l++ {
		if s := db.score(v, l); s >= bestScore {
			best, bestScore = l, s
		}
	}
	if best < 0 {
		return nil
	}
	c := &compaction{level: best}
	if best == 0 {
		c.inputs[0] = append([]*FileMeta(nil), v.Levels[0]...) // L0 tables overlap: take them all
	} else {
		// Round robin through the level so every key range gets its turn.
		files := v.Levels[best]
		pick := files[0]
		if ptr := db.compactPtr[best]; ptr != nil {
			for _, f := range files {
				if base.Compare(f.Largest, ptr) > 0 {
					pick = f
					break
				}
			}
		}
		c.inputs[0] = []*FileMeta{pick}
	}
	lo, hi := keyRange(c.inputs[0])
	c.inputs[1] = v.overlapping(best+1, lo, hi)
	return c
}

func keyRange(files []*FileMeta) (lo, hi []byte) {
	for _, f := range files {
		if lo == nil || bytes.Compare(f.smallestUK(), lo) < 0 {
			lo = f.smallestUK()
		}
		if hi == nil || bytes.Compare(f.largestUK(), hi) > 0 {
			hi = f.largestUK()
		}
	}
	return lo, hi
}

// maybeCompact runs compactions until every level is under its target.
func (db *DB) maybeCompact() error {
	if db.opts.DisableAutoCompaction {
		return nil
	}
	for {
		c := db.pickCompaction()
		if c == nil {
			return nil
		}
		if err := db.runCompaction(c); err != nil {
			return err
		}
	}
}

// CompactAll flushes the memtable and merges every level down into the
// deepest one that holds data, dropping all overwritten values and
// tombstones no snapshot needs.
func (db *DB) CompactAll() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if err := db.flushLocked(); err != nil {
		return err
	}
	last := 1
	for l := range db.current.Levels {
		if len(db.current.Levels[l]) > 0 {
			last = max(last, l)
		}
	}
	for l := 0; l < last; l++ {
		v := db.current
		if len(v.Levels[l]) == 0 {
			continue
		}
		c := &compaction{level: l, manual: true}
		c.inputs[0] = append([]*FileMeta(nil), v.Levels[l]...)
		lo, hi := keyRange(c.inputs[0])
		c.inputs[1] = v.overlapping(l+1, lo, hi)
		if err := db.runCompaction(c); err != nil {
			return err
		}
	}
	return db.maybeCompact()
}

// isBaseLevelForKey reports whether no level below out can hold ukey,
// in which case a tombstone for it has nothing left to hide.
func (db *DB) isBaseLevelForKey(out int, ukey []byte) bool {
	v := db.current
	for l := out + 1; l < len(v.Levels); l++ {
		if v.fileFor(l, ukey) != nil {
			return false
		}
	}
	return true
}

func (db *DB) runCompaction(c *compaction) error {
	out := c.level + 1
	e := &versionEdit{}
	for i, files := range c.inputs {
		for _, f := range files {
			e.deleted = append(e.deleted, levelNum{c.level + i, f.Num})
		}
	}
	if c.level > 0 {
		_, hi := keyRange(c.inputs[0])
		e.pointers = append(e.pointers, levelKey{c.level, base.MakeKey(nil, hi, 0, base.KindDelete)})
	}

	// Tables that overlap nothing below, and not each other, can move
	// down without a rewrite. Sequential inserts make this the common case.
	if !c.manual && len(c.inputs[1]) == 0 && disjoint(c.inputs[0]) {
		for _, f := range c.inputs[0] {
			e.added = append(e.added, levelFile{out, f})
		}
		if err := db.logAndApply(e); err != nil {
			return err
		}
		db.stats.trivialMoves++
		db.stats.compactions++
		return nil
	}

	var iters []internalIter
	var readBytes int64
	for _, files := range c.inputs {
		for _, f := range files {
			r, err := db.table(f.Num)
			if err != nil {
				return err
			}
			iters = append(iters, r.NewIter())
			readBytes += int64(f.Size)
		}
	}
	it := newMergingIter(iters)
	smallestSnap := db.smallestSnapshot()

	var outputs []*FileMeta
	var w *sstable.Writer
	var wNum uint64
	finish := func() error {
		if w == nil {
			return nil
		}
		m, err := w.Finish()
		w = nil
		if err != nil {
			return err
		}
		outputs = append(outputs, &FileMeta{Num: wNum, Size: m.Size, Entries: m.Entries, Smallest: m.Smallest, Largest: m.Largest})
		return nil
	}

	var curUK []byte
	hasCur := false
	lastSeqForKey := uint64(0)
	for it.First(); it.Valid(); it.Next() {
		key := it.Key()
		uk := base.UserKey(key)
		if !hasCur || !bytes.Equal(uk, curUK) {
			curUK = append(curUK[:0], uk...)
			hasCur = true
			lastSeqForKey = base.MaxSeq + 1 // no newer entry seen yet
			// Cut output files only between user keys, so no key spans two
			// tables in a sorted level.
			if w != nil && int64(w.EstimatedSize()) >= db.opts.TargetFileSize {
				if err := finish(); err != nil {
					return err
				}
			}
		}
		seq := base.Seq(key)
		drop := false
		if lastSeqForKey <= smallestSnap {
			// A newer entry for this key is visible to every reader.
			drop = true
		} else if base.KindOf(key) == base.KindDelete && seq <= smallestSnap && db.isBaseLevelForKey(out, uk) {
			// A tombstone nobody can see past, with nothing below to hide.
			drop = true
		}
		lastSeqForKey = seq
		if drop {
			db.stats.droppedEntries++
			continue
		}
		if w == nil {
			wNum = db.nextFile
			db.nextFile++
			f, err := db.fs.Create(tableName(wNum))
			if err != nil {
				return err
			}
			w = sstable.NewWriter(f, db.tableOptions())
		}
		if err := w.Add(key, it.Value()); err != nil {
			w.Finish()
			return err
		}
	}
	if err := it.Err(); err != nil {
		if w != nil {
			w.Finish()
		}
		return err
	}
	if err := finish(); err != nil {
		return err
	}
	var written int64
	for _, m := range outputs {
		e.added = append(e.added, levelFile{out, m})
		written += int64(m.Size)
	}
	if err := db.logAndApply(e); err != nil {
		return err
	}
	db.stats.compactions++
	db.stats.compactRead += readBytes
	db.stats.compactWritten += written
	if out < len(db.stats.levelRead) {
		db.stats.levelRead[out] += readBytes
		db.stats.levelWritten[out] += written
	}
	db.deleteObsolete()
	return nil
}

// disjoint reports whether no two of the tables share a user key.
func disjoint(files []*FileMeta) bool {
	sorted := append([]*FileMeta(nil), files...)
	sort.Slice(sorted, func(i, j int) bool { return base.Compare(sorted[i].Smallest, sorted[j].Smallest) < 0 })
	for i := 1; i < len(sorted); i++ {
		if bytes.Compare(sorted[i-1].largestUK(), sorted[i].smallestUK()) >= 0 {
			return false
		}
	}
	return true
}
