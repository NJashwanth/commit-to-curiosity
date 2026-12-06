package kv

import (
	"bytes"
	"strings"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

func entry(i uint64, c *Command) raft.Entry {
	e := raft.Entry{Term: 1, Index: i}
	if c != nil {
		e.Data = Encode(*c)
	}
	return e
}

func TestApplyOps(t *testing.T) {
	s := New()
	steps := []struct {
		c    *Command
		want string
	}{
		{nil, ""},
		{&Command{Client: 1, Seq: 1, Op: Put, Key: "k", Value: "a"}, "a"},
		{&Command{Client: 1, Seq: 2, Op: Append, Key: "k", Value: "b"}, "ab"},
		{&Command{Client: 2, Seq: 1, Op: Get, Key: "k"}, "ab"},
		{&Command{Client: 2, Seq: 2, Op: Get, Key: "missing"}, ""},
	}
	for i, st := range steps {
		a, err := s.Apply(entry(uint64(i+1), st.c))
		if err != nil || a.Result != st.want || a.Duplicate {
			t.Fatalf("step %d: %+v %v", i, a, err)
		}
	}
	if s.Index() != 5 || s.Len() != 1 || s.Read("k") != "ab" {
		t.Fatal("state")
	}
	if _, err := s.Apply(entry(9, nil)); err == nil {
		t.Fatal("gap in indexes must fail")
	}
}

func TestRetriedCommandRunsOnce(t *testing.T) {
	for _, noDedup := range []bool{false, true} {
		s := New()
		s.NoDedup = noDedup
		c := Command{Client: 7, Seq: 1, Op: Append, Key: "k", Value: "x"}
		s.Apply(entry(1, &c))
		a, _ := s.Apply(entry(2, &c)) // the same command committed twice
		if want := map[bool]string{false: "x", true: "xx"}[noDedup]; s.Read("k") != want || a.Result != want {
			t.Fatalf("noDedup=%v: value %q result %q", noDedup, s.Read("k"), a.Result)
		}
		if a.Duplicate == noDedup {
			t.Fatalf("noDedup=%v: duplicate flag %v", noDedup, a.Duplicate)
		}
	}
	// An older seq than the session's is a stale retry: no effect, no result.
	s := New()
	s.Apply(entry(1, &Command{Client: 7, Seq: 2, Op: Put, Key: "k", Value: "new"}))
	a, _ := s.Apply(entry(2, &Command{Client: 7, Seq: 1, Op: Put, Key: "k", Value: "old"}))
	if !a.Duplicate || a.Result != "" || s.Read("k") != "new" {
		t.Fatalf("%+v %q", a, s.Read("k"))
	}
}

func TestDecodeErrors(t *testing.T) {
	for _, bad := range []string{`{`, `{"c":1,"s":1,"o":"del","k":"x"}`, `{"o":"get","k":"x"}`} {
		if _, err := Decode([]byte(bad)); err == nil {
			t.Fatalf("%s decoded", bad)
		}
	}
	s := New()
	if _, err := s.Apply(raft.Entry{Term: 1, Index: 1, Data: []byte("junk")}); err == nil || !strings.Contains(err.Error(), "bad command") {
		t.Fatalf("got %v", err)
	}
}

func TestSnapshotRoundTrip(t *testing.T) {
	a := New()
	a.Apply(entry(1, &Command{Client: 1, Seq: 1, Op: Put, Key: "x", Value: "1"}))
	a.Apply(entry(2, &Command{Client: 2, Seq: 4, Op: Append, Key: "y", Value: "2"}))
	b := New()
	if err := b.Restore(a.Snapshot()); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a.Snapshot(), b.Snapshot()) || b.Index() != 2 || b.Read("y") != "2" {
		t.Fatal("round trip")
	}
	// The sessions came along: a retry of client 2's seq 4 is deduplicated.
	r, _ := b.Apply(entry(3, &Command{Client: 2, Seq: 4, Op: Append, Key: "y", Value: "2"}))
	if !r.Duplicate || b.Read("y") != "2" {
		t.Fatal("sessions lost in snapshot")
	}
	if err := b.Restore([]byte("nope")); err == nil {
		t.Fatal("bad snapshot accepted")
	}
	if err := b.Restore([]byte(`{"i":3}`)); err != nil || b.Len() != 0 {
		t.Fatal("empty maps")
	}
	b.Apply(entry(4, &Command{Client: 1, Seq: 1, Op: Put, Key: "z", Value: "ok"}))
	if b.Read("z") != "ok" {
		t.Fatal("restored store must be usable")
	}
}
