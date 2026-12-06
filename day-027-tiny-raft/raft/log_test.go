package raft

import (
	"strings"
	"testing"
)

func ents(terms ...uint64) []Entry {
	out := make([]Entry, len(terms))
	for i, t := range terms {
		out[i] = Entry{Term: t, Index: uint64(i + 1)}
	}
	return out
}

func mustPanic(t *testing.T, want string, f func()) {
	t.Helper()
	defer func() {
		r := recover()
		if r == nil {
			t.Fatalf("expected panic containing %q", want)
		}
		if !strings.Contains(r.(string), want) {
			t.Fatalf("panic %q does not contain %q", r, want)
		}
	}()
	f()
}

func TestEmptyLog(t *testing.T) {
	var l Log
	if l.FirstIndex() != 1 || l.LastIndex() != 0 || l.LastTerm() != 0 || l.Len() != 0 {
		t.Fatalf("bad empty log: first %d last %d", l.FirstIndex(), l.LastIndex())
	}
	if term, ok := l.Term(0); !ok || term != 0 {
		t.Fatal("index 0 should have term 0")
	}
	if _, ok := l.Term(1); ok {
		t.Fatal("index 1 should be missing")
	}
	if l.Entries(1, 1) != nil {
		t.Fatal("empty range should be nil")
	}
}

func TestAppendTermEntries(t *testing.T) {
	var l Log
	l.Append(ents(1, 1, 2, 3)...)
	if l.LastIndex() != 4 || l.LastTerm() != 3 {
		t.Fatalf("last %d/%d", l.LastIndex(), l.LastTerm())
	}
	got := l.Entries(2, 4)
	if len(got) != 2 || got[0].Index != 2 || got[1].Term != 2 {
		t.Fatalf("entries %+v", got)
	}
	got[0].Term = 99
	if tm, _ := l.Term(2); tm != 1 {
		t.Fatal("Entries must return a copy")
	}
	if e := l.Entry(4); e.Term != 3 {
		t.Fatalf("entry 4 %+v", e)
	}
	mustPanic(t, "append index", func() { l.Append(Entry{Term: 3, Index: 9}) })
	mustPanic(t, "outside log", func() { l.Entry(5) })
	mustPanic(t, "outside log", func() { l.Entries(3, 6) })
}

func TestTruncateDoesNotAlias(t *testing.T) {
	var l Log
	l.Append(ents(1, 1, 1, 1)...)
	view := l.entries[:4]
	l.TruncateFrom(3)
	l.Append(Entry{Term: 2, Index: 3})
	if view[2].Term != 1 {
		t.Fatal("append after truncate wrote into an old slice")
	}
	if l.LastIndex() != 3 || l.LastTerm() != 2 {
		t.Fatalf("last %d/%d", l.LastIndex(), l.LastTerm())
	}
	l.TruncateFrom(10) // past the end is a no-op
	if l.LastIndex() != 3 {
		t.Fatal("truncate past end changed the log")
	}
	mustPanic(t, "inside snapshot", func() { l.TruncateFrom(0) })
}

func TestCompactAndReset(t *testing.T) {
	var l Log
	l.Append(ents(1, 1, 2, 2, 3)...)
	l.CompactTo(3)
	if l.SnapIndex() != 3 || l.SnapTerm() != 2 || l.FirstIndex() != 4 || l.LastIndex() != 5 {
		t.Fatalf("after compact: snap %d/%d first %d last %d", l.SnapIndex(), l.SnapTerm(), l.FirstIndex(), l.LastIndex())
	}
	if _, ok := l.Term(2); ok {
		t.Fatal("compacted index should be gone")
	}
	if tm, ok := l.Term(3); !ok || tm != 2 {
		t.Fatal("snapshot point keeps its term")
	}
	l.CompactTo(2) // already compacted
	if l.SnapIndex() != 3 {
		t.Fatal("compacting backwards changed the log")
	}
	l.CompactTo(5)
	if l.Len() != 0 || l.LastIndex() != 5 || l.LastTerm() != 3 {
		t.Fatal("compacting everything should keep last index and term")
	}
	l.Append(Entry{Term: 4, Index: 6})
	l.ResetTo(20, 7)
	if l.LastIndex() != 20 || l.LastTerm() != 7 || l.Len() != 0 {
		t.Fatal("reset")
	}
	mustPanic(t, "inside snapshot", func() { l.TruncateFrom(20) })
}

func TestTermRuns(t *testing.T) {
	var l Log
	l.Append(ents(1, 1, 2, 2, 2, 4, 4)...)
	cases := []struct{ i, first uint64 }{{1, 1}, {2, 1}, {3, 3}, {5, 3}, {6, 6}, {7, 6}, {9, 9}}
	for _, c := range cases {
		if got := l.FirstIndexOfTerm(c.i); got != c.first {
			t.Errorf("FirstIndexOfTerm(%d) = %d, want %d", c.i, got, c.first)
		}
	}
	for _, c := range []struct {
		term uint64
		idx  uint64
		ok   bool
	}{{1, 2, true}, {2, 5, true}, {3, 0, false}, {4, 7, true}, {5, 0, false}} {
		idx, ok := l.LastIndexOfTerm(c.term)
		if idx != c.idx || ok != c.ok {
			t.Errorf("LastIndexOfTerm(%d) = %d,%v want %d,%v", c.term, idx, ok, c.idx, c.ok)
		}
	}
	l.CompactTo(5)
	if got := l.FirstIndexOfTerm(6); got != 6 {
		t.Fatalf("first index stops at FirstIndex, got %d", got)
	}
	if idx, ok := l.LastIndexOfTerm(2); !ok || idx != 5 {
		t.Fatal("snapshot point counts for its own term")
	}
	if _, ok := l.LastIndexOfTerm(1); ok {
		t.Fatal("term 1 is compacted away")
	}
}

func TestIsUpToDate(t *testing.T) {
	var l Log
	l.Append(ents(1, 2, 2)...)
	cases := []struct {
		idx, term uint64
		want      bool
	}{
		{3, 2, true},  // identical
		{4, 2, true},  // longer, same term
		{2, 2, false}, // shorter, same term
		{1, 3, true},  // later term beats length
		{9, 1, false}, // earlier term loses whatever its length
	}
	for _, c := range cases {
		if got := l.IsUpToDate(c.idx, c.term); got != c.want {
			t.Errorf("IsUpToDate(%d, %d) = %v", c.idx, c.term, got)
		}
	}
}

func TestStorageCountsWrites(t *testing.T) {
	s := NewStorage()
	s.setHardState(1, 2)
	s.setHardState(1, 2) // unchanged, no write
	s.append()           // nothing, no write
	s.append(ents(1, 1, 1)...)
	s.truncateFrom(3)
	if s.Writes != 3 || s.Term != 1 || s.Vote != 2 || s.Log.LastIndex() != 2 {
		t.Fatalf("storage %+v", s)
	}
	s.saveSnapshot(Snapshot{Index: 1, Term: 1, Data: []byte("x")})
	if s.Log.SnapIndex() != 1 || s.Log.LastIndex() != 2 || s.Writes != 4 {
		t.Fatal("saveSnapshot should compact")
	}
	// The log holds entry 2 with term 1, so installing a snapshot at 2/1 keeps
	// nothing after it but also loses nothing it should have kept.
	s.append(Entry{Term: 2, Index: 3})
	s.installSnapshot(Snapshot{Index: 2, Term: 1})
	if s.Log.SnapIndex() != 2 || s.Log.LastIndex() != 3 {
		t.Fatalf("matching snapshot should keep suffix, last %d", s.Log.LastIndex())
	}
	s.installSnapshot(Snapshot{Index: 3, Term: 5})
	if s.Log.LastIndex() != 3 || s.Log.LastTerm() != 5 || s.Log.Len() != 0 {
		t.Fatal("conflicting snapshot should replace the log")
	}
}

func TestMsgTypeString(t *testing.T) {
	if MsgApp.String() != "App" || MsgType(42).String() != "MsgType(42)" {
		t.Fatal("names")
	}
	m := Message{Type: MsgVote, From: 1, To: 2, Term: 3}
	if m.String() != "Vote 1->2 t3" {
		t.Fatal(m.String())
	}
}
