package raft

import "fmt"

// Compact tells the node that the application has saved its state as of
// index (which it has already applied) in data. The node stores the snapshot
// and drops the log entries it covers. A follower that later needs those
// entries gets the snapshot instead.
func (n *Node) Compact(index uint64, data []byte) {
	if index > n.applied {
		panic(fmt.Sprintf("raft: n%d compact at %d past applied %d", n.id, index, n.applied))
	}
	if index <= n.st.Log.SnapIndex() {
		return
	}
	term, _ := n.st.Log.Term(index)
	n.st.saveSnapshot(Snapshot{Index: index, Term: term, Data: data})
}

func (n *Node) sendSnapshot(id NodeID) {
	snap := n.st.Snapshot
	n.send(Message{Type: MsgSnap, To: id, Snapshot: &snap})
	// Wait for the reply before sending anything else.
	pr := n.prs[id]
	pr.Probe = true
	pr.Paused = true
	pr.SnapWait = n.cfg.ElectionTick
}

// handleSnapshot is the follower side of InstallSnapshot.
func (n *Node) handleSnapshot(m Message) {
	snap := *m.Snapshot
	if snap.Index <= n.commit {
		// Nothing new: we have committed at least this much already.
		n.send(Message{Type: MsgAppResp, To: m.From, Match: n.commit})
		return
	}
	n.st.installSnapshot(snap)
	n.commit = snap.Index
	n.pendingSnap = &snap
	n.send(Message{Type: MsgAppResp, To: m.From, Match: snap.Index})
}
