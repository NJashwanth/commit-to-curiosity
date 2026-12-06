package raft

import (
	"fmt"
	"testing"
)

// testNet is a tiny synchronous network for unit tests: messages are delivered
// in order, immediately, unless a link is cut or a node is down.
type testNet struct {
	t       *testing.T
	nodes   map[NodeID]*Node
	stores  map[NodeID]*Storage
	cfg     Config
	ids     []NodeID
	cut     map[[2]NodeID]bool
	down    map[NodeID]bool
	applied map[NodeID][]Entry
	snaps   map[NodeID]*Snapshot
	sent    []Message
	drop    func(Message) bool
}

func newTestNet(t *testing.T, size int, tweak func(*Config)) *testNet {
	tn := &testNet{
		t: t, nodes: map[NodeID]*Node{}, stores: map[NodeID]*Storage{},
		cut: map[[2]NodeID]bool{}, down: map[NodeID]bool{},
		applied: map[NodeID][]Entry{}, snaps: map[NodeID]*Snapshot{},
	}
	for i := 1; i <= size; i++ {
		tn.ids = append(tn.ids, NodeID(i))
	}
	tn.cfg = Config{Peers: tn.ids, ElectionTick: 10, HeartbeatTick: 1, Seed: 7}
	if tweak != nil {
		tweak(&tn.cfg)
	}
	for _, id := range tn.ids {
		tn.stores[id] = NewStorage()
		tn.start(id)
	}
	return tn
}

func (tn *testNet) start(id NodeID) {
	cfg := tn.cfg
	cfg.ID = id
	tn.nodes[id] = NewNode(cfg, tn.stores[id])
	tn.applied[id] = nil
	tn.snaps[id] = nil
	delete(tn.down, id)
}

func (tn *testNet) crash(id NodeID) { tn.down[id] = true }

func (tn *testNet) isolate(id NodeID) {
	for _, o := range tn.ids {
		if o != id {
			tn.cut[[2]NodeID{id, o}] = true
			tn.cut[[2]NodeID{o, id}] = true
		}
	}
}

func (tn *testNet) heal() { tn.cut = map[[2]NodeID]bool{} }

// flush delivers messages until the network is quiet.
func (tn *testNet) flush() {
	for round := 0; round < 10000; round++ {
		var queue []Message
		for _, id := range tn.ids {
			if tn.down[id] {
				continue
			}
			rd := tn.nodes[id].Ready()
			if rd.Snapshot != nil {
				tn.snaps[id] = rd.Snapshot
				tn.applied[id] = nil
			}
			tn.applied[id] = append(tn.applied[id], rd.Committed...)
			queue = append(queue, rd.Messages...)
		}
		if len(queue) == 0 {
			return
		}
		for _, m := range queue {
			tn.sent = append(tn.sent, m)
			if tn.down[m.To] || tn.cut[[2]NodeID{m.From, m.To}] || (tn.drop != nil && tn.drop(m)) {
				continue
			}
			tn.nodes[m.To].Step(m)
		}
	}
	tn.t.Fatal("network never went quiet")
}

func (tn *testNet) tick(n int) {
	for i := 0; i < n; i++ {
		for _, id := range tn.ids {
			if !tn.down[id] {
				tn.nodes[id].Tick()
			}
		}
		tn.flush()
	}
}

// campaign forces id to time out now.
func (tn *testNet) campaign(id NodeID) {
	nd := tn.nodes[id]
	for nd.State() != Leader && nd.State() != Candidate && nd.State() != PreCandidate {
		nd.Tick()
	}
	tn.flush()
}

func (tn *testNet) leader() NodeID {
	var lead NodeID
	for _, id := range tn.ids {
		if !tn.down[id] && tn.nodes[id].State() == Leader {
			if lead != None && tn.nodes[lead].Term() == tn.nodes[id].Term() {
				tn.t.Fatalf("two leaders in term %d", tn.nodes[id].Term())
			}
			if lead == None || tn.nodes[id].Term() > tn.nodes[lead].Term() {
				lead = id
			}
		}
	}
	return lead
}

func (tn *testNet) mustLeader() NodeID {
	tn.t.Helper()
	for i := 0; i < 100; i++ {
		if l := tn.leader(); l != None {
			return l
		}
		tn.tick(1)
	}
	tn.t.Fatal("no leader elected")
	return None
}

func (tn *testNet) propose(id NodeID, s string) uint64 {
	tn.t.Helper()
	idx, _, ok := tn.nodes[id].Propose([]byte(s))
	if !ok {
		tn.t.Fatalf("n%d refused proposal", id)
	}
	tn.flush()
	return idx
}

func (tn *testNet) countSent(t MsgType) int {
	c := 0
	for _, m := range tn.sent {
		if m.Type == t {
			c++
		}
	}
	return c
}

// data returns the non-no-op payloads node id has applied.
func (tn *testNet) data(id NodeID) string {
	s := ""
	if tn.snaps[id] != nil {
		s = fmt.Sprintf("[snap@%d]", tn.snaps[id].Index)
	}
	for _, e := range tn.applied[id] {
		if e.Data != nil {
			s += string(e.Data)
		}
	}
	return s
}
