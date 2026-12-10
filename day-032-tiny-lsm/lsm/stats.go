package lsm

import (
	"fmt"
	"strings"
	"sync/atomic"
)

type counters struct {
	userBytes, walBytes, flushBytes int64
	flushes                         int
	compactions, trivialMoves       int
	compactRead, compactWritten     int64
	droppedEntries                  int64
	levelRead, levelWritten         [16]int64 // by output level
	gets, tableProbes               atomic.Int64
}

// LevelStats describes one level.
type LevelStats struct {
	Files        int
	Bytes        int64
	Target       int64 // 0 for L0
	Score        float64
	BytesRead    int64 // compaction input, counted at the output level
	BytesWritten int64 // flushes count toward L0
}

// Stats is a snapshot of the store's counters.
type Stats struct {
	Levels                 []LevelStats
	UserBytes              int64 // keys and values written by the caller
	WALBytes               int64
	FlushBytes             int64
	CompactionBytesRead    int64
	CompactionBytesWritten int64
	Flushes                int
	Compactions            int
	TrivialMoves           int
	DroppedEntries         int64 // overwritten or deleted entries compactions removed
	MemtableBytes          int64
	MemtableEntries        int
	LastSeq                uint64
	Gets                   int64
	TableProbes            int64 // tables searched by Get (after key range checks)
	BloomChecks            int64
	BloomNegatives         int64
	BlockReads             int64
	BlockReadBytes         int64
	CacheHits              int64
	CacheBytes             int64
	Recovery               Recovery
}

// WriteAmp is bytes written to tables and the log per byte the caller wrote.
func (s Stats) WriteAmp() float64 {
	if s.UserBytes == 0 {
		return 0
	}
	return float64(s.WALBytes+s.FlushBytes+s.CompactionBytesWritten) / float64(s.UserBytes)
}

// TableBytes is the total size of every live table.
func (s Stats) TableBytes() int64 {
	var n int64
	for _, l := range s.Levels {
		n += l.Bytes
	}
	return n
}

// Stats returns the current counters.
func (db *DB) Stats() Stats {
	db.mu.Lock()
	defer db.mu.Unlock()
	s := Stats{
		UserBytes: db.stats.userBytes, WALBytes: db.stats.walBytes, FlushBytes: db.stats.flushBytes,
		CompactionBytesRead: db.stats.compactRead, CompactionBytesWritten: db.stats.compactWritten,
		Flushes: db.stats.flushes, Compactions: db.stats.compactions, TrivialMoves: db.stats.trivialMoves,
		DroppedEntries: db.stats.droppedEntries,
		MemtableBytes:  db.mem.Bytes(), MemtableEntries: db.mem.Len(), LastSeq: db.lastSeq,
		Gets: db.stats.gets.Load(), TableProbes: db.stats.tableProbes.Load(),
		BloomChecks: db.rstats.BloomChecks.Load(), BloomNegatives: db.rstats.BloomNegatives.Load(),
		BlockReads: db.rstats.BlockReads.Load(), BlockReadBytes: db.rstats.BlockBytes.Load(),
		CacheHits: db.rstats.CacheHits.Load(), CacheBytes: db.cache.Used(),
		Recovery: db.recovery,
	}
	for l, files := range db.current.Levels {
		ls := LevelStats{Files: len(files), Bytes: levelBytes(files), Score: db.score(db.current, l)}
		if l > 0 {
			ls.Target = db.opts.maxBytes(l)
		}
		if l < len(db.stats.levelRead) {
			ls.BytesRead, ls.BytesWritten = db.stats.levelRead[l], db.stats.levelWritten[l]
		}
		if l == 0 {
			ls.BytesWritten += db.stats.flushBytes
		}
		s.Levels = append(s.Levels, ls)
	}
	return s
}

func mib(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.2f GiB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}

// String renders the level table like LevelDB's "leveldb.stats".
func (s Stats) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "level  files        size      target  score  compaction read  written\n")
	for l, ls := range s.Levels {
		if ls.Files == 0 && ls.BytesWritten == 0 {
			continue
		}
		target := "-"
		if ls.Target > 0 {
			target = mib(ls.Target)
		}
		fmt.Fprintf(&b, "L%-5d %5d %11s %11s %6.2f %16s %10s\n", l, ls.Files, mib(ls.Bytes), target, ls.Score, mib(ls.BytesRead), mib(ls.BytesWritten))
	}
	fmt.Fprintf(&b, "memtable: %d entries, %s; last sequence %d\n", s.MemtableEntries, mib(s.MemtableBytes), s.LastSeq)
	fmt.Fprintf(&b, "writes: %s from the caller, %s log, %s flushed, %s compacted; write amplification %.2f\n",
		mib(s.UserBytes), mib(s.WALBytes), mib(s.FlushBytes), mib(s.CompactionBytesWritten), s.WriteAmp())
	fmt.Fprintf(&b, "flushes %d, compactions %d (%d trivial moves), %d stale entries dropped\n", s.Flushes, s.Compactions, s.TrivialMoves, s.DroppedEntries)
	if s.Gets > 0 {
		fmt.Fprintf(&b, "gets %d: %.2f tables searched per get, %d of %d filter checks skipped a table, %d block reads, %d cache hits\n",
			s.Gets, float64(s.TableProbes)/float64(s.Gets), s.BloomNegatives, s.BloomChecks, s.BlockReads, s.CacheHits)
	}
	return b.String()
}
