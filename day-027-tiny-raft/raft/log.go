package raft

import "fmt"

// Log is the replicated log after compaction: everything up to and including
// snapIndex lives only in the snapshot, and entries[i] has index snapIndex+1+i.
type Log struct {
	snapIndex uint64
	snapTerm  uint64
	entries   []Entry
}

// SnapIndex is the index of the last entry folded into the snapshot (0 if none).
func (l *Log) SnapIndex() uint64 { return l.snapIndex }

// SnapTerm is the term of the entry at SnapIndex.
func (l *Log) SnapTerm() uint64 { return l.snapTerm }

// FirstIndex is the index of the first entry still held in memory.
func (l *Log) FirstIndex() uint64 { return l.snapIndex + 1 }

// LastIndex is the index of the last entry, or SnapIndex when the log is empty.
func (l *Log) LastIndex() uint64 { return l.snapIndex + uint64(len(l.entries)) }

// Len is the number of entries held in memory.
func (l *Log) Len() int { return len(l.entries) }

// LastTerm is the term of the last entry.
func (l *Log) LastTerm() uint64 {
	t, _ := l.Term(l.LastIndex())
	return t
}

// Term returns the term of entry i. It reports false when i was compacted away
// or is past the end; the snapshot point itself still has a known term.
func (l *Log) Term(i uint64) (uint64, bool) {
	switch {
	case i == l.snapIndex:
		return l.snapTerm, true
	case i < l.snapIndex || i > l.LastIndex():
		return 0, false
	}
	return l.entries[i-l.snapIndex-1].Term, true
}

// Entry returns entry i, which must be in memory.
func (l *Log) Entry(i uint64) Entry {
	l.mustHold(i)
	return l.entries[i-l.snapIndex-1]
}

// Entries returns a copy of the entries in [lo, hi). The copy matters: the
// slice ends up inside messages that sit in a network queue while the log
// below them is truncated and appended to.
func (l *Log) Entries(lo, hi uint64) []Entry {
	if lo >= hi {
		return nil
	}
	l.mustHold(lo)
	l.mustHold(hi - 1)
	out := make([]Entry, hi-lo)
	copy(out, l.entries[lo-l.snapIndex-1:hi-l.snapIndex-1])
	return out
}

// Append adds entries that must start right after LastIndex.
func (l *Log) Append(ents ...Entry) {
	for _, e := range ents {
		if e.Index != l.LastIndex()+1 {
			panic(fmt.Sprintf("raft: append index %d after last %d", e.Index, l.LastIndex()))
		}
		l.entries = append(l.entries, e)
	}
}

// TruncateFrom drops entry i and everything after it.
func (l *Log) TruncateFrom(i uint64) {
	if i <= l.snapIndex {
		panic(fmt.Sprintf("raft: truncate at %d inside snapshot %d", i, l.snapIndex))
	}
	if i > l.LastIndex() {
		return
	}
	// Reallocate rather than reslice so later appends never write into an
	// array that an older slice still points at.
	kept := make([]Entry, i-l.snapIndex-1)
	copy(kept, l.entries)
	l.entries = kept
}

// CompactTo folds entries up to and including i into the snapshot point.
func (l *Log) CompactTo(i uint64) {
	if i <= l.snapIndex {
		return
	}
	l.mustHold(i)
	term, _ := l.Term(i)
	rest := make([]Entry, l.LastIndex()-i)
	copy(rest, l.entries[i-l.snapIndex:])
	l.snapIndex, l.snapTerm, l.entries = i, term, rest
}

// ResetTo throws the whole log away and starts again after (index, term).
func (l *Log) ResetTo(index, term uint64) {
	l.snapIndex, l.snapTerm, l.entries = index, term, nil
}

// FirstIndexOfTerm walks back from i and returns the first index of the run of
// entries that share i's term, never going below FirstIndex.
func (l *Log) FirstIndexOfTerm(i uint64) uint64 {
	t, ok := l.Term(i)
	if !ok {
		return i
	}
	for i > l.FirstIndex() {
		pt, _ := l.Term(i - 1)
		if pt != t {
			break
		}
		i--
	}
	return i
}

// LastIndexOfTerm returns the last index whose entry has term t.
func (l *Log) LastIndexOfTerm(t uint64) (uint64, bool) {
	for i := len(l.entries) - 1; i >= 0; i-- {
		switch et := l.entries[i].Term; {
		case et == t:
			return l.entries[i].Index, true
		case et < t:
			return 0, false
		}
	}
	if l.snapTerm == t && l.snapIndex > 0 {
		return l.snapIndex, true
	}
	return 0, false
}

// IsUpToDate is the election restriction from section 5.4.1: a log with a
// later last term wins, and with equal last terms the longer log wins.
func (l *Log) IsUpToDate(lastIndex, lastTerm uint64) bool {
	return lastTerm > l.LastTerm() || (lastTerm == l.LastTerm() && lastIndex >= l.LastIndex())
}

func (l *Log) mustHold(i uint64) {
	if i <= l.snapIndex || i > l.LastIndex() {
		panic(fmt.Sprintf("raft: index %d outside log [%d, %d]", i, l.FirstIndex(), l.LastIndex()))
	}
}
