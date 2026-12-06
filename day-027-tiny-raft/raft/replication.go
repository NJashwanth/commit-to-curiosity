package raft

import "slices"

// Propose appends data to the log if this node is the leader and returns the
// index and term the entry was given. The entry is only committed once a
// majority stores it, and it can still be lost if this leader is deposed
// first, so callers must watch the applied entry at that index and check that
// its term matches.
func (n *Node) Propose(data []byte) (index, term uint64, ok bool) {
	if n.state != Leader {
		return 0, 0, false
	}
	if data == nil {
		data = []byte{} // nil is reserved for no-ops
	}
	e := n.appendEntry(data)
	n.bcastAppend()
	return e.Index, e.Term, true
}

func (n *Node) appendEntry(data []byte) Entry {
	e := Entry{Term: n.st.Term, Index: n.st.Log.LastIndex() + 1, Data: data}
	n.st.append(e)
	n.prs[n.id].Match = e.Index
	n.prs[n.id].Next = e.Index + 1
	n.maybeCommit() // a single-node cluster commits on its own
	return e
}

func (n *Node) bcastAppend() {
	for _, id := range n.peers {
		if id != n.id {
			n.sendAppend(id)
		}
	}
}

// sendAppend sends peer id whatever it is missing: entries from Next on, or
// the snapshot if those entries were compacted away.
func (n *Node) sendAppend(id NodeID) {
	pr := n.prs[id]
	if pr.Paused {
		return
	}
	prev := pr.Next - 1
	prevTerm, ok := n.st.Log.Term(prev)
	if !ok {
		n.sendSnapshot(id)
		return
	}
	last := min(n.st.Log.LastIndex(), prev+uint64(n.cfg.MaxEntriesPerMsg))
	ents := n.st.Log.Entries(pr.Next, last+1)
	n.send(Message{Type: MsgApp, To: id, PrevIndex: prev, PrevTerm: prevTerm, Entries: ents, Commit: n.commit})
	if pr.Probe {
		pr.Paused = true
	} else if len(ents) > 0 {
		// Replicate mode: assume it arrives and keep streaming.
		pr.Next = last + 1
	}
}

// handleAppend is the follower side of AppendEntries.
func (n *Node) handleAppend(m Message) {
	if m.PrevIndex < n.commit {
		// Everything up to commit is already known to match the leader.
		n.send(Message{Type: MsgAppResp, To: m.From, Match: n.commit})
		return
	}
	log := &n.st.Log
	if t, ok := log.Term(m.PrevIndex); !ok || t != m.PrevTerm {
		n.send(n.rejectAppend(m))
		return
	}
	// Skip entries we already have; truncate at the first conflict.
	ents := m.Entries
	for len(ents) > 0 {
		t, ok := log.Term(ents[0].Index)
		if !ok {
			break
		}
		if t != ents[0].Term {
			// PrevIndex >= commit, so this never touches a committed entry.
			n.st.truncateFrom(ents[0].Index)
			break
		}
		ents = ents[1:]
	}
	n.st.append(ents...)
	lastNew := m.PrevIndex + uint64(len(m.Entries))
	if c := min(m.Commit, lastNew); c > n.commit {
		n.commit = c
	}
	n.send(Message{Type: MsgAppResp, To: m.From, Match: lastNew})
}

// rejectAppend builds the reply for a log that does not match at PrevIndex,
// with hints so the leader can skip back a whole term at once.
func (n *Node) rejectAppend(m Message) Message {
	r := Message{Type: MsgAppResp, To: m.From, Reject: true}
	log := &n.st.Log
	if m.PrevIndex > log.LastIndex() {
		r.ConflictIndex = log.LastIndex() + 1
		return r
	}
	r.ConflictTerm, _ = log.Term(m.PrevIndex)
	r.ConflictIndex = log.FirstIndexOfTerm(m.PrevIndex)
	return r
}

func (n *Node) stepLeader(m Message) {
	if m.Type != MsgAppResp {
		return
	}
	pr := n.prs[m.From]
	if pr == nil {
		return
	}
	pr.Active = true
	pr.Paused = false
	pr.SnapWait = 0
	if m.Reject {
		next := m.ConflictIndex
		if m.ConflictTerm != 0 {
			if i, ok := n.st.Log.LastIndexOfTerm(m.ConflictTerm); ok {
				next = i + 1
			}
		}
		pr.Next = max(min(next, pr.Next-1), pr.Match+1, 1)
		pr.Probe = true
		n.sendAppend(m.From)
		return
	}
	if m.Match > pr.Match {
		pr.Match = m.Match
	}
	pr.Next = max(pr.Next, pr.Match+1)
	pr.Probe = false
	if n.maybeCommit() {
		n.bcastAppend() // tell everyone about the new commit index now
	} else if pr.Next <= n.st.Log.LastIndex() {
		n.sendAppend(m.From)
	}
}

// maybeCommit advances commit to the highest index stored on a majority, but
// only if that entry is from the current term (section 5.4.2). Committing an
// older entry by counting replicas is the Figure 8 bug.
func (n *Node) maybeCommit() bool {
	matches := make([]uint64, 0, len(n.peers))
	for _, id := range n.peers {
		matches = append(matches, n.prs[id].Match)
	}
	slices.Sort(matches)
	mid := matches[len(matches)-n.quorum()]
	if mid <= n.commit {
		return false
	}
	if t, _ := n.st.Log.Term(mid); t != n.st.Term && !n.cfg.Unsafe.CommitPriorTerm {
		return false
	}
	n.commit = mid
	return true
}
