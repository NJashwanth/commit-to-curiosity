package raft

import (
	"strings"
	"testing"
)

func TestCompactRules(t *testing.T) {
	tn := newTestNet(t, 1, nil)
	tn.campaign(1)
	tn.propose(1, "a")
	n := tn.nodes[1]
	mustPanic(t, "past applied", func() { n.Compact(9, nil) })
	n.Compact(2, []byte("a"))
	if n.Log().SnapIndex() != 2 || n.Storage().Snapshot.Term != 1 {
		t.Fatal("compact")
	}
	n.Compact(1, nil) // behind the snapshot: ignored
	if string(n.Storage().Snapshot.Data) != "a" {
		t.Fatal("older compact replaced the snapshot")
	}
}

func TestLaggingFollowerGetsSnapshot(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.crash(3)
	for _, s := range []string{"a", "b", "c", "d"} {
		tn.propose(1, s)
	}
	// Both live nodes snapshot "abc" (through index 4) and drop the entries.
	for _, id := range []NodeID{1, 2} {
		tn.nodes[id].Compact(4, []byte("abc"))
	}
	// n3 comes back but every snapshot to it is lost for 25 ticks: the
	// leader resends once per election timeout, not once per heartbeat.
	tn.start(3)
	tn.drop = func(m Message) bool { return m.Type == MsgSnap }
	tn.sent = nil
	tn.tick(25)
	if got := tn.countSent(MsgSnap); got < 2 || got > 3 {
		t.Fatalf("snapshots sent in 25 ticks of loss: %d", got)
	}
	tn.drop = nil
	tn.sent = nil
	tn.tick(11)
	if tn.countSent(MsgSnap) != 1 {
		t.Fatalf("snapshots sent: %d", tn.countSent(MsgSnap))
	}
	if got := tn.data(3); got != "[snap@4]d" {
		t.Fatalf("n3 applied %q", got)
	}
	if string(tn.snaps[3].Data) != "abc" {
		t.Fatal("snapshot payload")
	}
	// After a restart n3 reloads its snapshot before anything else.
	tn.crash(3)
	tn.start(3)
	rd := tn.nodes[3].Ready()
	if rd.Snapshot == nil || rd.Snapshot.Index != 4 || tn.nodes[3].Applied() != 4 {
		t.Fatalf("restart ready %+v", rd)
	}
}

func TestSnapshotHandling(t *testing.T) {
	st := NewStorage()
	st.Term = 2
	st.append(Entry{Term: 1, Index: 1}, Entry{Term: 2, Index: 2}, Entry{Term: 2, Index: 3})
	f := NewNode(Config{ID: 2, Peers: []NodeID{1, 2}}, st)
	f.Step(Message{Type: MsgApp, From: 1, To: 2, Term: 2, PrevIndex: 3, PrevTerm: 2, Commit: 1})
	f.Ready()
	// Old news: commit is already past it.
	f.Step(Message{Type: MsgSnap, From: 1, To: 2, Term: 2, Snapshot: &Snapshot{Index: 1, Term: 1}})
	if r := f.Ready().Messages[0]; r.Match != 1 {
		t.Fatalf("stale snapshot reply %+v", r)
	}
	// A snapshot whose last entry we hold keeps the suffix after it.
	f.Step(Message{Type: MsgSnap, From: 1, To: 2, Term: 2, Snapshot: &Snapshot{Index: 2, Term: 2, Data: []byte("s")}})
	rd := f.Ready()
	if rd.Snapshot == nil || rd.Messages[0].Match != 2 || f.Log().LastIndex() != 3 || f.Commit() != 2 {
		t.Fatalf("install %+v %v", rd, f)
	}
	// A candidate that receives a snapshot follows its sender.
	for f.State() != Candidate {
		f.Tick()
	}
	f.Step(Message{Type: MsgSnap, From: 1, To: 2, Term: f.Term(), Snapshot: &Snapshot{Index: 9, Term: 3}})
	if f.State() != Follower || f.Lead() != 1 || f.Log().LastIndex() != 9 {
		t.Fatalf("candidate install %v", f)
	}
}

func TestStaleTermSnapshotGetsTermReply(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.campaign(2)
	n2 := tn.nodes[2]
	n2.Step(Message{Type: MsgSnap, From: 3, To: 2, Term: 1, Snapshot: &Snapshot{Index: 5, Term: 1}})
	rd := n2.Ready()
	if len(rd.Messages) != 1 || rd.Messages[0].Term != n2.Term() || !strings.Contains(rd.Messages[0].String(), "AppResp") {
		t.Fatalf("%+v", rd.Messages)
	}
}
